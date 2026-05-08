"""
Train V8 DelightingNet on V7 dewarp -> flat-lit GT pairs.

Prerequisite: run `generate_v7_dewarps.py` first to populate `data_v8/`.

Usage:
    .venv/bin/python train_v8.py --total_epochs 30 --batch_size 16 --lr 1e-4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dataset_loader import SSIMLoss
from model_v8 import DelightingNet


class V8PairDataset(Dataset):
    def __init__(self, root: Path, augment: bool = False):
        self.files = sorted(Path(root).glob("*.npz"))
        self.augment = augment
        if len(self.files) == 0:
            raise FileNotFoundError(f"No .npz pairs under {root}. Run generate_v7_dewarps.py first.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        dewarp = torch.from_numpy(d["dewarp"]).float()
        gt = torch.from_numpy(d["gt"]).float()
        if self.augment:
            # photometric jitter to encourage lighting invariance
            if torch.rand(()) < 0.5:
                gain = 0.7 + 0.6 * torch.rand(())
                bias = -0.1 + 0.2 * torch.rand(())
                dewarp = (dewarp * gain + bias).clamp(0, 1)
            if torch.rand(()) < 0.3:
                gamma = 0.7 + 0.6 * torch.rand(())
                dewarp = dewarp.clamp(1e-4, 1).pow(gamma)
        return dewarp, gt


def vgg_perceptual_loss(pred: torch.Tensor, target: torch.Tensor, vgg_features) -> torch.Tensor:
    """L1 on intermediate VGG16 features. pred, target in [0, 1], [B, 3, H, W]."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=pred.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=pred.device).view(1, 3, 1, 1)
    p = (pred - mean) / std
    t = (target - mean) / std
    fp = vgg_features(p)
    ft = vgg_features(t)
    return F.l1_loss(fp, ft)


def build_vgg_features(device):
    from torchvision.models import vgg16, VGG16_Weights
    vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval().to(device)
    for p in vgg.parameters():
        p.requires_grad = False
    return vgg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data_v8")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--log_dir", default="logs")
    ap.add_argument("--run_name", default="v8")
    ap.add_argument("--total_epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--w_l1", type=float, default=0.5)
    ap.add_argument("--w_ssim", type=float, default=1.0)
    ap.add_argument("--w_vgg", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    Path(args.ckpt_dir).mkdir(exist_ok=True)
    Path(args.log_dir).mkdir(exist_ok=True)
    log_path = Path(args.log_dir) / f"train_log_{args.run_name}.jsonl"
    log_f = log_path.open("w")

    train_ds = V8PairDataset(Path(args.data_dir) / "train", augment=True)
    val_ds = V8PairDataset(Path(args.data_dir) / "val", augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    print(f"V8 train n={len(train_ds)}  val n={len(val_ds)}")

    model = DelightingNet(base=32).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"V8 DelightingNet params={n_params/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.total_epochs, eta_min=1e-6)

    ssim_loss = SSIMLoss(data_range=1.0, channel=3).to(device)
    vgg_features = build_vgg_features(device) if args.w_vgg > 0 else None

    best_val = float("inf")
    for epoch in range(args.total_epochs):
        t0 = time.time()
        model.train()
        tr_total = tr_l1 = tr_ssim = tr_vgg = 0.0
        n = 0
        for dewarp, gt in train_loader:
            dewarp = dewarp.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(dewarp)
            out_f = out.float()
            l1 = F.l1_loss(out_f, gt)
            ssim_l = ssim_loss(out_f, gt)
            vgg_l = vgg_perceptual_loss(out_f, gt, vgg_features) if vgg_features is not None else torch.zeros((), device=device)
            loss = args.w_l1 * l1 + args.w_ssim * ssim_l + args.w_vgg * vgg_l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bsz = dewarp.size(0)
            tr_total += loss.item() * bsz; tr_l1 += l1.item() * bsz
            tr_ssim += ssim_l.item() * bsz; tr_vgg += float(vgg_l) * bsz
            n += bsz
        tr_total /= n; tr_l1 /= n; tr_ssim /= n; tr_vgg /= n

        model.eval()
        v_total = v_l1 = v_ssim = 0.0
        nv = 0
        with torch.no_grad():
            for dewarp, gt in val_loader:
                dewarp = dewarp.to(device); gt = gt.to(device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(dewarp)
                out_f = out.float()
                l1 = F.l1_loss(out_f, gt); ssim_l = ssim_loss(out_f, gt)
                loss = args.w_l1 * l1 + args.w_ssim * ssim_l
                bsz = dewarp.size(0)
                v_total += loss.item() * bsz; v_l1 += l1.item() * bsz
                v_ssim += ssim_l.item() * bsz; nv += bsz
        v_total /= nv; v_l1 /= nv; v_ssim /= nv

        sched.step()
        dt = time.time() - t0
        rec = dict(epoch=epoch, train_loss=tr_total, train_l1=tr_l1, train_ssim=tr_ssim,
                   train_vgg=tr_vgg, val_loss=v_total, val_l1=v_l1, val_ssim_loss=v_ssim,
                   val_ssim=1.0 - v_ssim, lr=opt.param_groups[0]["lr"], time_sec=dt)
        log_f.write(json.dumps(rec) + "\n"); log_f.flush()
        print(f"epoch {epoch:3d} | train {tr_total:.4f} (l1 {tr_l1:.4f} ssim {tr_ssim:.4f} vgg {tr_vgg:.4f}) "
              f"| val {v_total:.4f} val_ssim {1.0 - v_ssim:.4f} | {dt:.1f}s")

        if v_total < best_val:
            best_val = v_total
            torch.save(
                dict(epoch=epoch, args=args, model_state=model.state_dict(),
                     val_loss=v_total, val_ssim=1.0 - v_ssim),
                Path(args.ckpt_dir) / f"best_{args.run_name}.pt",
            )
    torch.save(
        dict(epoch=args.total_epochs - 1, args=args, model_state=model.state_dict(),
             val_loss=v_total, val_ssim=1.0 - v_ssim),
        Path(args.ckpt_dir) / f"last_{args.run_name}.pt",
    )
    log_f.close()


if __name__ == "__main__":
    main()
