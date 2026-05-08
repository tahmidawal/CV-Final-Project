"""
Pre-generate V7 dewarps for the entire dataset, used as V8 training inputs.

Pipeline (all on GPU, batched):
  1. V7 forward pass -> predicted forward UV map.
  2. forward_scatter_dewarp(input_rgb, pred_uv) -> dewarped image + weights.
  3. Save (dewarp, gt) pairs as .npz.

V8 will learn to fill holes + delight + sharpen this output simultaneously.

Usage:
    .venv/bin/python generate_v7_dewarps.py \\
        --ckpt checkpoints/best_v7.pt \\
        --out_dir data_v8 \\
        --img_size 448
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dataset_loader import get_dataloaders
from differentiable_dewarp import forward_scatter_dewarp
from model import DocumentUVNet


_IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def denorm(t: torch.Tensor) -> torch.Tensor:
    mean = _IMNET_MEAN.to(t.device, t.dtype)
    std = _IMNET_STD.to(t.device, t.dtype)
    return (t * std + mean).clamp(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best_v7.pt")
    ap.add_argument("--data_dir", default="renders/synthetic_data_pitch_sweep")
    ap.add_argument("--backbone_name", default="facebook/dinov2-large")
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--canvas_size", type=int, default=448)
    ap.add_argument("--out_dir", default="data_v8")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "val").mkdir(parents=True, exist_ok=True)

    print(f"Loading V7 from {args.ckpt} ...")
    model = DocumentUVNet(
        backbone_name=args.backbone_name, img_size=args.img_size, with_warp=False
    ).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    train_loader, val_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=(args.img_size, args.img_size),
        use_uv=True,
        use_border=True,
    )

    for split, loader in (("train", train_loader), ("val", val_loader)):
        idx = 0
        for batch in tqdm(loader, desc=f"v7 dewarp [{split}]"):
            rgb_norm = batch["rgb"].to(device)
            gt_norm = batch["ground_truth"].to(device)
            mask = batch["uv_mask"].to(device)

            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred_uv = model(rgb_norm)                          # [B, 2, H, W]
            pred_uv = pred_uv.float()
            rgb = denorm(rgb_norm)
            gt = denorm(gt_norm)

            with torch.no_grad():
                dewarp, weights = forward_scatter_dewarp(
                    rgb, pred_uv, mask, out_size=args.canvas_size, flip_v=True
                )
            dewarp = dewarp.float().cpu().numpy()
            gt_np = gt.float().cpu().numpy()

            # Resize gt to canvas_size if mismatched
            if gt_np.shape[-1] != args.canvas_size:
                gt_t = torch.from_numpy(gt_np)
                gt_t = torch.nn.functional.interpolate(
                    gt_t, size=(args.canvas_size, args.canvas_size),
                    mode="bilinear", align_corners=False
                )
                gt_np = gt_t.numpy()

            for b in range(rgb.shape[0]):
                np.savez_compressed(
                    out / split / f"{idx:06d}.npz",
                    dewarp=dewarp[b].astype(np.float32),
                    gt=gt_np[b].astype(np.float32),
                )
                idx += 1
        print(f"{split}: wrote {idx} samples to {out / split}")


if __name__ == "__main__":
    main()
