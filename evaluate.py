"""
Evaluate DocumentUVNet on the val split.

Two modes:
  Default ("matched") — dewarp at the training resolution (matches the
                        loader's resize) and compare against the resized GT.
  --native            — predict UV at training res, upsample to the native
                        RGB resolution, dewarp at 512, compare to native GT.
                        This is the apples-to-apples way to compare against
                        the GT-UV oracle (which lives at native resolution).

Reports masked UV-L1 (in [0,1]) on the model output, plus SSIM and PSNR on the
dewarped image. Saves a few side-by-side panels for qualitative inspection.

Reconstruction is done with `uv_dewarp.dewarp_with_uv` (numpy forward-scatter)
applied to the predicted UV map; this matches the dataset's UV convention.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim

from dataset_loader import get_dataloaders
from model import DocumentUVNet
from uv_dewarp import dewarp_with_uv, load_rgb, load_uv


IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def denormalize_to_uint8(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().float().cpu().numpy().transpose(1, 2, 0)
    arr = arr * IMNET_STD + IMNET_MEAN
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255).astype(np.uint8)


def uv_to_rgb_uint8(uv: torch.Tensor) -> np.ndarray:
    """[2,H,W] in [0,1] -> [H,W,3] uint8 with B=0."""
    arr = uv.detach().float().cpu().numpy().transpose(1, 2, 0)
    arr = np.concatenate([arr, np.zeros_like(arr[..., :1])], axis=-1)
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255).astype(np.uint8)


def upsample_uv_to(uv_pred_b: torch.Tensor, target_hw: tuple[int, int]) -> np.ndarray:
    """uv_pred_b: [2,H,W] -> numpy [target_h, target_w, 2] bilinear-upsampled."""
    target_h, target_w = target_hw
    up = F.interpolate(
        uv_pred_b.unsqueeze(0).float(),
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    )[0]
    return up.cpu().numpy().transpose(1, 2, 0)


def evaluate(
    model: DocumentUVNet,
    loader,
    device,
    out_dir: Path,
    n_save: int,
    native: bool,
    data_dir: Path,
    out_size_native: int = 512,
) -> dict:
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    uv_l1s = []
    ssims = []
    psnrs = []
    saved = 0

    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            uv_gt = batch["uv"].to(device, non_blocking=True)
            mask = batch["uv_mask"].to(device, non_blocking=True)
            gt_imgs = batch["ground_truth"]
            filenames = batch["filename"]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(rgb)
                # Two-head model returns (uv, warped, flow); single-head returns uv.
                uv_pred = out[0] if isinstance(out, tuple) else out
            uv_pred = uv_pred.float()

            # UV-L1 metric is computed at training resolution (where supervision lives).
            diff = (uv_pred - uv_gt).abs() * mask
            n_pix = mask.sum() * 2
            uv_l1s.append((diff.sum() / n_pix.clamp(min=1.0)).item())

            B = rgb.shape[0]
            for i in range(B):
                fname = filenames[i] if isinstance(filenames, list) else filenames
                if native:
                    # Load native rgb + gt + foreground mask from disk.
                    rgb_native = load_rgb(data_dir / "rgb" / f"{fname}.jpg")
                    gt_native = np.asarray(
                        Image.open(data_dir / "ground_truth" / f"{fname}.png").convert("RGB")
                    )
                    if gt_native.shape[:2] != (out_size_native, out_size_native):
                        gt_native = np.asarray(
                            Image.fromarray(gt_native).resize(
                                (out_size_native, out_size_native), Image.BILINEAR
                            )
                        )

                    _, fg_mask_native = load_uv(data_dir / "uv" / f"{fname}.png")
                    if fg_mask_native.shape != rgb_native.shape[:2]:
                        fg_mask_native = np.asarray(
                            Image.fromarray(fg_mask_native.astype(np.uint8) * 255).resize(
                                (rgb_native.shape[1], rgb_native.shape[0]), Image.NEAREST
                            )
                        ) > 127

                    uv_native = upsample_uv_to(uv_pred[i], rgb_native.shape[:2])
                    pred_flat = dewarp_with_uv(
                        rgb_native, uv_native, out_size=out_size_native, mask=fg_mask_native
                    )
                    gt_for_metric = gt_native
                else:
                    # Matched-res eval: dewarp at the loader's resolution.
                    out_size = gt_imgs.shape[-1]
                    rgb_np = denormalize_to_uint8(rgb[i])
                    gt_np = denormalize_to_uint8(gt_imgs[i])
                    uv_np = uv_pred[i].cpu().numpy().transpose(1, 2, 0)
                    fg_mask_np = mask[i, 0].cpu().numpy().astype(bool)
                    pred_flat = dewarp_with_uv(
                        rgb_np, uv_np, out_size=out_size, mask=fg_mask_np
                    )
                    if gt_np.shape[:2] != (out_size, out_size):
                        gt_for_metric = np.asarray(
                            Image.fromarray(gt_np).resize((out_size, out_size), Image.BILINEAR)
                        )
                    else:
                        gt_for_metric = gt_np

                ssims.append(
                    sk_ssim(gt_for_metric, pred_flat, channel_axis=2, data_range=255)
                )
                psnrs.append(sk_psnr(gt_for_metric, pred_flat, data_range=255))

                if saved < n_save:
                    if native:
                        # Build a 4-column panel using native-res images.
                        h = out_size_native
                        rgb_panel = np.asarray(
                            Image.fromarray(rgb_native).resize((h, h), Image.BILINEAR)
                        )
                        uv_rgb = uv_to_rgb_uint8(uv_pred[i])
                        uv_rgb_panel = np.asarray(
                            Image.fromarray(uv_rgb).resize((h, h), Image.NEAREST)
                        )
                        panel = np.concatenate(
                            [rgb_panel, uv_rgb_panel, pred_flat, gt_for_metric], axis=1
                        )
                    else:
                        out_size = gt_imgs.shape[-1]
                        uv_rgb = uv_to_rgb_uint8(uv_pred[i])
                        if uv_rgb.shape[:2] != (out_size, out_size):
                            uv_rgb = np.asarray(
                                Image.fromarray(uv_rgb).resize((out_size, out_size), Image.NEAREST)
                            )
                        rgb_panel = np.asarray(
                            Image.fromarray(rgb_np).resize((out_size, out_size), Image.BILINEAR)
                        )
                        panel = np.concatenate(
                            [rgb_panel, uv_rgb, pred_flat, gt_for_metric], axis=1
                        )
                    Image.fromarray(panel).save(out_dir / f"sample_{saved:02d}.png")
                    saved += 1

    return {
        "uv_l1": float(np.mean(uv_l1s)),
        "ssim_mean": float(np.mean(ssims)),
        "ssim_median": float(np.median(ssims)),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_median": float(np.median(psnrs)),
        "n_samples": len(ssims),
        "mode": "native" if native else "matched",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--data_dir", default="renders/synthetic_data_pitch_sweep")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_dir", default="outputs/eval")
    ap.add_argument("--n_save", type=int, default=12)
    ap.add_argument("--metrics_path", default=None)
    ap.add_argument("--backbone_name", default="facebook/dinov2-small")
    ap.add_argument("--native", action="store_true",
                    help="Evaluate at native rgb/gt resolution (out_size=512).")
    ap.add_argument("--out_size_native", type=int, default=512)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    # Prefer the backbone/img_size/with_warp the checkpoint was trained with.
    backbone_name = ckpt.get("args", {}).get("backbone_name", args.backbone_name)
    img_size = ckpt.get("args", {}).get("img_size", args.img_size)
    with_warp = ckpt.get("args", {}).get("with_warp", False)

    model = DocumentUVNet(
        img_size=img_size, backbone_name=backbone_name, with_warp=with_warp
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded {args.ckpt} (epoch={ckpt.get('epoch')}, val_loss={ckpt.get('val_loss'):.4f})")
    print(f"  backbone={backbone_name}  img_size={img_size}  with_warp={with_warp}  "
          f"mode={'native' if args.native else 'matched'}")

    _, val_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_split=0.8,
        use_uv=True,
        use_border=False,
        img_size=(img_size, img_size),
        num_workers=args.num_workers,
        random_seed=42,
    )

    out_dir = Path(args.out_dir)
    metrics = evaluate(
        model, val_loader, device, out_dir,
        n_save=args.n_save, native=args.native,
        data_dir=Path(args.data_dir),
        out_size_native=args.out_size_native,
    )

    metrics_path = Path(args.metrics_path) if args.metrics_path else (out_dir / "metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nVal metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:14s} {v:.4f}")
        else:
            print(f"  {k:14s} {v}")


if __name__ == "__main__":
    main()
