"""
Smoke test: verifies torch+CUDA, dataset, and saves a single labeled sample.
Run with:  .venv/bin/python verify_setup.py
"""
from pathlib import Path

import torch

from dataset_loader import DocumentDataset, visualize_sample

DATA_DIR = "renders/synthetic_data_pitch_sweep"
OUT = Path("outputs/dataset_sample.png")


def main():
    print(f"torch              = {torch.__version__}")
    print(f"cuda available     = {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device             = {torch.cuda.get_device_name(0)}")
        print(f"compute capability = {torch.cuda.get_device_capability(0)}")

    ds = DocumentDataset(
        data_dir=DATA_DIR,
        use_uv=True,
        use_border=True,
        img_size=(256, 256),
    )
    print(f"samples            = {len(ds)}")

    sample = ds[0]
    for k, v in sample.items():
        if hasattr(v, "shape"):
            print(f"  {k:<13} shape={tuple(v.shape)} dtype={v.dtype}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    visualize_sample(sample, save_path=str(OUT), show=False, title=sample["filename"])


if __name__ == "__main__":
    main()
