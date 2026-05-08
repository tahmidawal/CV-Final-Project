"""Generate the 4-panel comparison figures the project brief requires:
[Input] -> [Predicted UV] -> [Rectified Result (V7+V8)] -> [Ground Truth]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset_loader import get_dataloaders
from differentiable_dewarp import forward_scatter_dewarp
from model import DocumentUVNet
from model_v8 import DelightingNet


_IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def denorm(t):
    m = _IM_MEAN.to(t.device, t.dtype)
    s = _IM_STD.to(t.device, t.dtype)
    return (t * s + m).clamp(0, 1)


def uv_viz(uv):
    """[2,H,W] in [0,1] -> [H,W,3] colored UV viz (R=u, G=v, B=0.4)."""
    h, w = uv.shape[1], uv.shape[2]
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[..., 0] = uv[0]
    img[..., 1] = uv[1]
    img[..., 2] = 0.4
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7_ckpt", default="checkpoints/best_v7.pt")
    ap.add_argument("--v8_ckpt", default="checkpoints/best_v8.pt")
    ap.add_argument("--data_dir", default="renders/synthetic_data_pitch_sweep")
    ap.add_argument("--out_dir", default="outputs/report_figures")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--indices", type=int, nargs="+", default=[0, 5, 9])
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading V7...")
    v7 = DocumentUVNet(backbone_name="facebook/dinov2-large", img_size=args.img_size).to(device).eval()
    v7.load_state_dict(torch.load(args.v7_ckpt, map_location=device, weights_only=False)["model_state"])
    print("Loading V8...")
    v8 = DelightingNet(base=32).to(device).eval()
    v8.load_state_dict(torch.load(args.v8_ckpt, map_location=device, weights_only=False)["model_state"])

    _, val_loader = get_dataloaders(
        data_dir=args.data_dir, batch_size=1, num_workers=0,
        img_size=(args.img_size, args.img_size), use_uv=True, use_border=True,
    )
    samples = list(val_loader)
    indices = args.indices[: args.n]

    for k, idx in enumerate(indices):
        if idx >= len(samples):
            continue
        b = samples[idx]
        rgb_norm = b["rgb"].to(device)
        gt_norm = b["ground_truth"].to(device)
        mask = b["uv_mask"].to(device)

        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred_uv = v7(rgb_norm).float()
        rgb = denorm(rgb_norm); gt = denorm(gt_norm)
        with torch.no_grad():
            v7_dewarp, _ = forward_scatter_dewarp(rgb, pred_uv, mask, out_size=args.img_size, flip_v=True)
            v8_out = v8(v7_dewarp).clamp(0, 1)

        rgb_np = rgb[0].cpu().numpy().transpose(1, 2, 0)
        uv_np = pred_uv[0].cpu().numpy()
        v8_np = v8_out[0].cpu().numpy().transpose(1, 2, 0)
        gt_np = gt[0].cpu().numpy().transpose(1, 2, 0)

        fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
        for ax, img, title in zip(
            axes,
            (rgb_np, uv_viz(uv_np), v8_np, gt_np),
            ("Input (warped)", "Predicted UV", "Rectified output", "Ground truth"),
        ):
            ax.imshow(np.clip(img, 0, 1)); ax.set_title(title, fontsize=11); ax.axis("off")
        plt.tight_layout()
        plt.savefig(out / f"comparison_{k}.png", dpi=120, bbox_inches="tight")
        plt.close()
        print(f"saved {out}/comparison_{k}.png")


if __name__ == "__main__":
    main()
