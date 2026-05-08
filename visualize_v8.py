"""Generate qualitative comparison: V7 dewarp | V8 output | GT for the val set."""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from model_v8 import DelightingNet
from train_v8 import V8PairDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best_v8.pt")
    ap.add_argument("--data_dir", default="data_v8/val")
    ap.add_argument("--out_dir", default="outputs/eval_v8")
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = V8PairDataset(Path(args.data_dir), augment=False)
    model = DelightingNet(base=32).to(device).eval()
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    for i in range(min(args.n, len(ds))):
        dewarp, gt = ds[i]
        with torch.no_grad():
            pred = model(dewarp.unsqueeze(0).to(device)).clamp(0, 1).cpu().squeeze(0)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, img, title in zip(
            axes,
            (dewarp.numpy().transpose(1, 2, 0),
             pred.numpy().transpose(1, 2, 0),
             gt.numpy().transpose(1, 2, 0)),
            ("V7 dewarp (V8 input)", "V8 output", "Ground truth"),
        ):
            ax.imshow(np.clip(img, 0, 1)); ax.set_title(title); ax.axis("off")
        plt.tight_layout()
        plt.savefig(out / f"sample_{i:02d}.png", dpi=110, bbox_inches="tight")
        plt.close()
    print(f"Saved {min(args.n, len(ds))} samples to {out}")


if __name__ == "__main__":
    main()
