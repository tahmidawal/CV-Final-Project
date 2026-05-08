"""
Folder-mode inference per the project brief's System Requirements:

    "the inference script must process a folder of images automatically
     without manual intervention. For every input crumpled_N.png, save
     rectified_N.png and predicted_uv_N.png (visualization)."

For each image in --input_dir, this script saves two files in --output_dir:
  * <stem>_rectified.png     — dewarped (flat) document
  * <stem>_predicted_uv.png  — UV map visualized as RG(0.4) image

If the input filename matches the brief's 'crumpled_N.<ext>' pattern, the
outputs are named exactly 'rectified_N.png' and 'predicted_uv_N.png'.

Usage:
    .venv/bin/python inference.py \\
        --input_dir path/to/folder/of/images \\
        --output_dir path/to/save \\
        --ckpt checkpoints/best_model.pth
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from differentiable_dewarp import forward_scatter_dewarp
from model import DocumentUVNet


_IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def denorm(t: torch.Tensor) -> torch.Tensor:
    m = _IM_MEAN.to(t.device, t.dtype)
    s = _IM_STD.to(t.device, t.dtype)
    return (t * s + m).clamp(0.0, 1.0)


def output_names(stem: str) -> tuple[str, str]:
    """Map input stem to (rectified_name, predicted_uv_name).

    'crumpled_N' -> ('rectified_N', 'predicted_uv_N') per the brief.
    Anything else -> ('<stem>_rectified', '<stem>_predicted_uv').
    """
    m = re.fullmatch(r"crumpled[_\-]?(\w+)", stem, re.IGNORECASE)
    if m:
        return f"rectified_{m.group(1)}", f"predicted_uv_{m.group(1)}"
    return f"{stem}_rectified", f"{stem}_predicted_uv"


def uv_to_rgb(uv: np.ndarray) -> np.ndarray:
    """[2,H,W] in [0,1] -> [H,W,3] uint8 visualization (R=u, G=v, B=0.4)."""
    h, w = uv.shape[1], uv.shape[2]
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[..., 0] = uv[0]
    img[..., 1] = uv[1]
    img[..., 2] = 0.4
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_dir", required=True, help="Folder of input images")
    ap.add_argument("--output_dir", required=True, help="Folder to save outputs")
    ap.add_argument("--ckpt", default="checkpoints/best_model.pth")
    ap.add_argument("--backbone_name", default="facebook/dinov2-large")
    ap.add_argument("--img_size", type=int, default=448, help="Input/canvas size; must be divisible by 14")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if not in_dir.is_dir():
        raise SystemExit(f"--input_dir not found or not a directory: {in_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[inference] device={device}  ckpt={args.ckpt}  size={args.img_size}")

    model = DocumentUVNet(backbone_name=args.backbone_name, img_size=args.img_size).to(device).eval()
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)

    pre = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in _IMG_EXT)
    if not files:
        raise SystemExit(f"No image files found in {in_dir} (looked for {sorted(_IMG_EXT)})")
    print(f"[inference] processing {len(files)} images...")

    for i, fp in enumerate(files):
        img = Image.open(fp).convert("RGB")
        rgb_norm = pre(img).unsqueeze(0).to(device)

        with torch.no_grad(), torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            pred_uv = model(rgb_norm).float()

        rgb = denorm(rgb_norm)
        # Foreground mask from predicted UV: confidence-based fallback (keep all pixels;
        # the splat naturally suppresses background since their UVs scatter incoherently)
        mask = torch.ones_like(rgb_norm[:, :1])
        with torch.no_grad():
            rectified, _ = forward_scatter_dewarp(rgb, pred_uv, mask, out_size=args.img_size, flip_v=True)

        rectified_np = (rectified[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        uv_np = pred_uv[0].cpu().numpy()
        uv_rgb = uv_to_rgb(uv_np)

        rec_name, uv_name = output_names(fp.stem)
        Image.fromarray(rectified_np).save(out_dir / f"{rec_name}.png")
        Image.fromarray(uv_rgb).save(out_dir / f"{uv_name}.png")
        print(f"[{i+1}/{len(files)}] {fp.name} -> {rec_name}.png + {uv_name}.png")

    print(f"[inference] done. wrote {2*len(files)} files to {out_dir}")


if __name__ == "__main__":
    main()
