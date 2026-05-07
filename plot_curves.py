"""
Plot training/validation loss curves from logs/train_log.jsonl.
Saves outputs/loss_curves.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    log_path = Path("logs/train_log.jsonl")
    out_path = Path("outputs/loss_curves.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"no log entries found in {log_path}")

    epochs = [r["epoch"] for r in rows]
    train_loss = [r["train_loss"] for r in rows]
    val_loss = [r["val_loss"] for r in rows]
    train_uv = [r["train_uv_l1"] for r in rows]
    val_uv = [r["val_uv_l1"] for r in rows]

    # Find phase boundary (first 'unfrozen' epoch).
    boundary = next((r["epoch"] for r in rows if r.get("phase") == "unfrozen"), None)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, train_loss, label="train", lw=2)
    axes[0].plot(epochs, val_loss, label="val", lw=2)
    axes[0].set_title("Total loss (UV-L1 + smoothness)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_uv, label="train UV-L1", lw=2)
    axes[1].plot(epochs, val_uv, label="val UV-L1", lw=2)
    axes[1].set_title("Masked UV-L1 (geometric error in [0,1])")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("UV-L1")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    if boundary is not None:
        for ax in axes:
            ax.axvline(boundary - 0.5, color="black", linestyle="--", alpha=0.4,
                       label="unfreeze")
            ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
