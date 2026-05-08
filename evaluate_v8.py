"""Sanity-check V8 with skimage SSIM/PSNR on the validation set."""
import argparse
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

from model_v8 import DelightingNet
from train_v8 import V8PairDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best_v8.pt")
    ap.add_argument("--data_dir", default="data_v8/val")
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = V8PairDataset(Path(args.data_dir), augment=False)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=2)

    model = DelightingNet(base=32).to(device).eval()
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded V8 ckpt from epoch {ckpt['epoch']}, train val_ssim={ckpt.get('val_ssim'):.4f}")

    ssim_v7, ssim_v8 = [], []
    psnr_v7, psnr_v8 = [], []
    for dewarp, gt in loader:
        dewarp_d = dewarp.to(device)
        with torch.no_grad():
            pred = model(dewarp_d).clamp(0, 1).cpu()
        for i in range(dewarp.size(0)):
            d = dewarp[i].numpy().transpose(1, 2, 0)
            g = gt[i].numpy().transpose(1, 2, 0)
            p = pred[i].numpy().transpose(1, 2, 0)
            ssim_v7.append(structural_similarity(g, d, channel_axis=2, data_range=1.0))
            ssim_v8.append(structural_similarity(g, p, channel_axis=2, data_range=1.0))
            psnr_v7.append(peak_signal_noise_ratio(g, d, data_range=1.0))
            psnr_v8.append(peak_signal_noise_ratio(g, p, data_range=1.0))
    print(f"\nVal set: {len(ssim_v7)} samples\n")
    print(f"V7 (input to V8) SSIM mean={np.mean(ssim_v7):.4f}  median={np.median(ssim_v7):.4f}  PSNR={np.mean(psnr_v7):.2f} dB")
    print(f"V8 (output)      SSIM mean={np.mean(ssim_v8):.4f}  median={np.median(ssim_v8):.4f}  PSNR={np.mean(psnr_v8):.2f} dB")
    print(f"\nDelta: SSIM +{np.mean(ssim_v8) - np.mean(ssim_v7):+.4f}  PSNR +{np.mean(psnr_v8) - np.mean(psnr_v7):+.2f} dB")


if __name__ == "__main__":
    main()
