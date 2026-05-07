"""
Train DocumentUVNet on the synthetic document dataset.

Two-phase schedule:
  Phase 1 (epochs 0..freeze_epochs-1): backbone frozen; train decoder + head only.
  Phase 2 (epochs freeze_epochs..): backbone unfrozen with discriminative LR
                                    (10x smaller than the decoder LR).

Loss: masked L1 on UV (foreground only) + TV smoothness on UV.
Mixed precision: bf16 autocast on Blackwell.

Usage:
    .venv/bin/python train.py --total_epochs 20 --freeze_epochs 5 --batch_size 32
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from dataset_loader import get_dataloaders
from differentiable_dewarp import forward_scatter_dewarp
from model import DocumentUVNet


_IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def denormalize_imagenet(t: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalized [B, 3, H, W] -> [0, 1] (clamped)."""
    mean = _IMNET_MEAN.to(t.device, t.dtype)
    std = _IMNET_STD.to(t.device, t.dtype)
    return (t * std + mean).clamp(0.0, 1.0)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 loss restricted to foreground pixels.

    pred, target: [B, C, H, W]. mask: [B, 1, H, W] in {0, 1}.
    """
    diff = (pred - target).abs() * mask  # broadcast across channels
    n_pixels = mask.sum() * pred.shape[1]
    return diff.sum() / n_pixels.clamp(min=1.0)


def tv_smoothness(uv: torch.Tensor) -> torch.Tensor:
    """Total-variation smoothness on UV. uv: [B, 2, H, W]."""
    dx = (uv[..., :, 1:] - uv[..., :, :-1]).abs().mean()
    dy = (uv[..., 1:, :] - uv[..., :-1, :]).abs().mean()
    return dx + dy


def run_epoch(
    model: DocumentUVNet,
    loader,
    optimizer,
    device,
    smoothness_weight: float,
    autocast_dtype,
    train: bool,
    image_l1_weight: float = 0.0,
    flow_tv_weight: float = 0.0,
    image_ssim_weight: float = 0.0,
    image_l1_scatter_weight: float = 0.0,
    ssim_fn=None,
) -> dict:
    if train:
        model.train()
        if not any(p.requires_grad for p in model.backbone.parameters()):
            model.backbone.eval()
    else:
        model.eval()

    use_scatter = image_ssim_weight > 0.0 or image_l1_scatter_weight > 0.0
    need_gt = model.with_warp or use_scatter

    sums = {"loss": 0.0, "uv_l1": 0.0, "uv_tv": 0.0, "img_l1": 0.0,
            "flow_tv": 0.0, "img_ssim": 0.0, "img_l1_scatter": 0.0}
    n_batches = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            uv_gt = batch["uv"].to(device, non_blocking=True)
            mask = batch["uv_mask"].to(device, non_blocking=True)
            gt_img = batch["ground_truth"].to(device, non_blocking=True) if need_gt else None

            with torch.amp.autocast("cuda", dtype=autocast_dtype):
                if model.with_warp:
                    uv_pred, warped, flow = model(rgb)
                else:
                    uv_pred = model(rgb)
                    warped = flow = None

                loss_uv = masked_l1(uv_pred, uv_gt, mask)
                loss_uv_tv = tv_smoothness(uv_pred)
                loss = loss_uv + smoothness_weight * loss_uv_tv

                loss_img_l1 = torch.tensor(0.0, device=device)
                loss_flow_tv = torch.tensor(0.0, device=device)
                if model.with_warp:
                    loss_img_l1 = (warped - gt_img).abs().mean()
                    loss_flow_tv = tv_smoothness(flow)
                    loss = loss + image_l1_weight * loss_img_l1 + flow_tv_weight * loss_flow_tv

                loss_img_ssim = torch.tensor(0.0, device=device)
                loss_img_l1_scatter = torch.tensor(0.0, device=device)
                if use_scatter:
                    # Forward-scatter dewarp lives in fp32 to keep scatter_add stable.
                    rgb_d = denormalize_imagenet(rgb).float()
                    gt_d = denormalize_imagenet(gt_img).float()
                    uv_f = uv_pred.float()
                    mask_f = mask.float()
                    out_size = rgb.shape[-1]
                    dewarp, w_canvas = forward_scatter_dewarp(
                        rgb_d, uv_f, mask_f, out_size=out_size
                    )
                    dewarp = dewarp.clamp(0.0, 1.0)

                    if image_ssim_weight > 0.0:
                        ssim_val = ssim_fn(dewarp, gt_d)
                        loss_img_ssim = 1.0 - ssim_val
                        loss = loss + image_ssim_weight * loss_img_ssim

                    if image_l1_scatter_weight > 0.0:
                        # Mask by per-cell coverage so empty (hole) cells don't contribute.
                        coverage = (w_canvas > 1e-2).float()
                        diff = (dewarp - gt_d).abs() * coverage
                        denom = coverage.sum() * 3 + 1.0
                        loss_img_l1_scatter = diff.sum() / denom
                        loss = loss + image_l1_scatter_weight * loss_img_l1_scatter

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            sums["loss"] += loss.item()
            sums["uv_l1"] += loss_uv.item()
            sums["uv_tv"] += loss_uv_tv.item()
            sums["img_l1"] += loss_img_l1.item()
            sums["flow_tv"] += loss_flow_tv.item()
            sums["img_ssim"] += loss_img_ssim.item()
            sums["img_l1_scatter"] += loss_img_l1_scatter.item()
            n_batches += 1

    return {k: v / n_batches for k, v in sums.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="renders/synthetic_data_pitch_sweep")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--freeze_epochs", type=int, default=5)
    ap.add_argument("--total_epochs", type=int, default=20)
    ap.add_argument("--lr_decoder", type=float, default=1e-4)
    ap.add_argument("--lr_backbone", type=float, default=1e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--smoothness_weight", type=float, default=0.01)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--log_dir", default="logs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backbone_name", default="facebook/dinov2-small")
    ap.add_argument("--run_name", default="")
    ap.add_argument("--with_warp", action="store_true",
                    help="Add the inverse-warp head and enable image-level losses.")
    ap.add_argument("--image_l1_weight", type=float, default=0.5,
                    help="Weight on L1(warped, ground_truth). Only used if --with_warp.")
    ap.add_argument("--flow_tv_weight", type=float, default=0.005,
                    help="Weight on TV(flow). Only used if --with_warp.")
    ap.add_argument("--init_from", default="",
                    help="Path to a checkpoint to warm-start from. Missing keys "
                         "(e.g. flow_head if loading a no-warp ckpt into a "
                         "with_warp model) are kept at their initial values.")
    ap.add_argument("--image_ssim_weight", type=float, default=0.0,
                    help="Weight on SSIM loss computed on the differentiable "
                         "forward-scatter dewarp of (rgb, uv_pred, mask). 0 disables.")
    ap.add_argument("--image_l1_scatter_weight", type=float, default=0.0,
                    help="Weight on L1(dewarp, gt) using the differentiable "
                         "forward-scatter dewarp. Masked by per-cell coverage. 0 disables.")
    args = ap.parse_args()

    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # Data
    img_size = (args.img_size, args.img_size)
    train_loader, val_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_split=0.8,
        use_uv=True,
        use_border=False,
        img_size=img_size,
        num_workers=args.num_workers,
        random_seed=args.seed,
    )

    # Model
    model = DocumentUVNet(
        img_size=args.img_size,
        backbone_name=args.backbone_name,
        with_warp=args.with_warp,
    ).to(device)
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        result = model.load_state_dict(ckpt["model_state"], strict=False)
        print(f"Warm-started from {args.init_from} (epoch={ckpt.get('epoch')})")
        if result.missing_keys:
            print(f"  missing keys (left at init): {result.missing_keys}")
        if result.unexpected_keys:
            print(f"  unexpected keys (ignored):   {result.unexpected_keys}")
    model.freeze_backbone()
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params: total={n_total/1e6:.1f}M, trainable (frozen phase)={n_train/1e6:.1f}M")

    # Optimizer with two parameter groups (decoder and backbone) so we can
    # apply discriminative learning rates after unfreezing.
    decoder_params = list(model.decoder_parameters())
    backbone_params = list(model.backbone.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": decoder_params, "lr": args.lr_decoder, "name": "decoder"},
            {"params": backbone_params, "lr": args.lr_backbone, "name": "backbone"},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.total_epochs, eta_min=1e-6
    )

    suffix = f"_{args.run_name}" if args.run_name else ""
    log_path = Path(args.log_dir) / f"train_log{suffix}.jsonl"
    log_path.write_text("")  # wipe any prior log for this run name

    ssim_fn = None
    if args.image_ssim_weight > 0:
        from pytorch_msssim import ssim as _ssim
        def ssim_fn(pred, target):
            return _ssim(pred, target, data_range=1.0, size_average=True)

    best_val = float("inf")
    history = []

    for epoch in range(args.total_epochs):
        if epoch == args.freeze_epochs:
            print(f"\n=== Unfreezing backbone at epoch {epoch} ===\n")
            model.unfreeze_backbone()
            n_train_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"trainable now = {n_train_after/1e6:.1f}M")

        t0 = time.time()
        train_stats = run_epoch(
            model, train_loader, optimizer, device, args.smoothness_weight, autocast_dtype,
            train=True, image_l1_weight=args.image_l1_weight, flow_tv_weight=args.flow_tv_weight,
            image_ssim_weight=args.image_ssim_weight,
            image_l1_scatter_weight=args.image_l1_scatter_weight,
            ssim_fn=ssim_fn,
        )
        val_stats = run_epoch(
            model, val_loader, optimizer, device, args.smoothness_weight, autocast_dtype,
            train=False, image_l1_weight=args.image_l1_weight, flow_tv_weight=args.flow_tv_weight,
            image_ssim_weight=args.image_ssim_weight,
            image_l1_scatter_weight=args.image_l1_scatter_weight,
            ssim_fn=ssim_fn,
        )
        scheduler.step()
        dt = time.time() - t0

        log = {
            "epoch": epoch,
            "phase": "frozen" if epoch < args.freeze_epochs else "unfrozen",
            "train_loss": train_stats["loss"],
            "train_uv_l1": train_stats["uv_l1"],
            "train_uv_tv": train_stats["uv_tv"],
            "train_img_l1": train_stats["img_l1"],
            "train_flow_tv": train_stats["flow_tv"],
            "train_img_ssim": train_stats["img_ssim"],
            "train_img_l1_scatter": train_stats["img_l1_scatter"],
            "val_loss": val_stats["loss"],
            "val_uv_l1": val_stats["uv_l1"],
            "val_img_l1": val_stats["img_l1"],
            "val_img_ssim": val_stats["img_ssim"],
            "val_img_l1_scatter": val_stats["img_l1_scatter"],
            "lr_decoder": optimizer.param_groups[0]["lr"],
            "lr_backbone": optimizer.param_groups[1]["lr"],
            "time_sec": dt,
        }
        history.append(log)
        with open(log_path, "a") as f:
            f.write(json.dumps(log) + "\n")
        extras = []
        if model.with_warp:
            extras.append(f"img {train_stats['img_l1']:.4f}/{val_stats['img_l1']:.4f}")
        if args.image_ssim_weight > 0:
            extras.append(f"ssim {train_stats['img_ssim']:.4f}/{val_stats['img_ssim']:.4f}")
        if args.image_l1_scatter_weight > 0:
            extras.append(f"l1s {train_stats['img_l1_scatter']:.4f}/{val_stats['img_l1_scatter']:.4f}")
        extras_str = " ".join(extras)
        print(
            f"epoch {epoch:3d} [{log['phase']:8s}] "
            f"train {train_stats['loss']:.4f} (uv {train_stats['uv_l1']:.4f}) | "
            f"val {val_stats['loss']:.4f} (uv {val_stats['uv_l1']:.4f}) | "
            f"{extras_str} {dt:.1f}s"
        )

        # Save best by val loss.
        if val_stats["loss"] < best_val:
            best_val = val_stats["loss"]
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "args": vars(args),
                "val_loss": val_stats["loss"],
                "val_uv_l1": val_stats["uv_l1"],
            }
            torch.save(ckpt, Path(args.ckpt_dir) / f"best{suffix}.pt")
            print(f"  -> saved best{suffix}.pt (val_loss={val_stats['loss']:.4f})")

    torch.save(
        {
            "epoch": args.total_epochs - 1,
            "model_state": model.state_dict(),
            "args": vars(args),
            "val_loss": val_stats["loss"],
            "val_uv_l1": val_stats["uv_l1"],
        },
        Path(args.ckpt_dir) / f"last{suffix}.pt",
    )

    print(f"\nDone. Best val loss = {best_val:.4f}")


if __name__ == "__main__":
    main()
