"""
Differentiable forward-scatter dewarp.

PyTorch implementation of the numpy `uv_dewarp.dewarp_with_uv` function,
using `scatter_add_` so the gradient flows back through the bilinear weights
(the fractional parts of u*W and v*H). The integer corner indices are
non-differentiable (they come from `floor`), but bilinear interpolation
itself is differentiable wrt the *fractional* offsets — exactly what F.grid_sample
relies on, just in the inverse direction (scatter instead of gather).

The hole-fill pass from `uv_dewarp.py` is NOT replicated here — it's a
post-processing step for visualization, not training. During training we
expose the un-normalized `weights` accumulator so the loss can mask holes
out (or weight the loss by coverage).
"""

from __future__ import annotations

import torch


def forward_scatter_dewarp(
    rgb: torch.Tensor,
    uv: torch.Tensor,
    mask: torch.Tensor | None,
    out_size: int,
    flip_v: bool = True,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        rgb:      [B, C, H, W] (any range; gradient flows wrt rgb, but typically
                  rgb is the model input which we don't optimize through here).
        uv:       [B, 2, H, W] in [0, 1]. Channel 0 = U (x-axis on flat canvas),
                  channel 1 = V (y-axis). Gradient flows wrt uv via the bilinear
                  fractional offsets.
        mask:     [B, 1, H, W] in {0, 1} or float. If given, only pixels where
                  mask>0 contribute. Use this to ignore background pixels whose
                  predicted UV is meaningless.
        out_size: side length of the (square) flat output canvas.
        flip_v:   v=0 conventionally lands at the BOTTOM of the texture; flip
                  here so the saved canvas reads top-to-bottom in screen
                  orientation (matches the numpy uv_dewarp convention).
        eps:      added to the weights denominator to avoid div-by-zero in
                  empty cells.
    Returns:
        canvas:  [B, C, out_size, out_size] — bilinear forward-splat dewarp.
        weights: [B, 1, out_size, out_size] — un-normalized per-cell weight
                 accumulator. Cells with weights ~ eps were never touched
                 (holes); useful for masking the image loss.
    """
    B, C, H, W = rgb.shape
    assert uv.shape == (B, 2, H, W), f"uv shape mismatch: {uv.shape} vs expected {(B, 2, H, W)}"

    u = uv[:, 0]  # [B, H, W]
    v = uv[:, 1]
    if flip_v:
        v = 1.0 - v

    fx = u * (out_size - 1)  # continuous canvas position
    fy = v * (out_size - 1)

    x0 = fx.floor().clamp(0, out_size - 1).long()
    y0 = fy.floor().clamp(0, out_size - 1).long()
    x1 = (x0 + 1).clamp(0, out_size - 1)
    y1 = (y0 + 1).clamp(0, out_size - 1)

    # Fractional offsets — differentiable wrt uv.
    wx = (fx - x0.to(fx.dtype)).clamp(0.0, 1.0)
    wy = (fy - y0.to(fy.dtype)).clamp(0.0, 1.0)

    w00 = (1.0 - wx) * (1.0 - wy)
    w01 = wx * (1.0 - wy)
    w10 = (1.0 - wx) * wy
    w11 = wx * wy

    if mask is not None:
        m = mask[:, 0]  # [B, H, W]
        w00 = w00 * m
        w01 = w01 * m
        w10 = w10 * m
        w11 = w11 * m

    # Flatten canvas to [B, C, out_size*out_size] for scatter_add along dim=2.
    canvas = torch.zeros(B, C, out_size * out_size, device=rgb.device, dtype=rgb.dtype)
    weights = torch.zeros(B, 1, out_size * out_size, device=rgb.device, dtype=rgb.dtype)
    rgb_flat = rgb.reshape(B, C, H * W)

    for w, ys, xs in [
        (w00, y0, x0),
        (w01, y0, x1),
        (w10, y1, x0),
        (w11, y1, x1),
    ]:
        # Linear index of target cell, broadcast across channels.
        lin_idx = (ys * out_size + xs).reshape(B, 1, H * W)  # [B, 1, H*W]
        idx_full = lin_idx.expand(-1, C, -1)  # [B, C, H*W]
        contrib = rgb_flat * w.reshape(B, 1, H * W)  # [B, C, H*W]
        canvas.scatter_add_(2, idx_full, contrib)
        weights.scatter_add_(2, lin_idx, w.reshape(B, 1, H * W))

    canvas = canvas.view(B, C, out_size, out_size)
    weights = weights.view(B, 1, out_size, out_size)
    canvas = canvas / (weights + eps)
    return canvas, weights


if __name__ == "__main__":
    # Smoke test: run on a real sample and compare to the numpy uv_dewarp.
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from uv_dewarp import dewarp_with_uv, load_rgb, load_uv

    data = Path("renders/synthetic_data_pitch_sweep")
    rgb_files = sorted(data.glob("rgb/*.jpg"))
    rgb_path = rgb_files[0]
    uv_path = data / "uv" / f"{rgb_path.stem}.png"

    rgb_np = load_rgb(rgb_path)  # [H, W, 3] uint8
    uv_np, fg = load_uv(uv_path)  # uv in [0,1] float, fg bool

    # Match shapes (some samples have rgb at native, uv resized).
    if uv_np.shape[:2] != rgb_np.shape[:2]:
        H, W = rgb_np.shape[:2]
        u = np.asarray(Image.fromarray(uv_np[..., 0]).resize((W, H), Image.BILINEAR))
        v = np.asarray(Image.fromarray(uv_np[..., 1]).resize((W, H), Image.BILINEAR))
        uv_np = np.stack([u, v], axis=-1).astype(np.float32)
        fg_resized = np.asarray(
            Image.fromarray(fg.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)
        ) > 127
        fg = fg_resized

    out_size = 256

    # Numpy reference
    ref = dewarp_with_uv(rgb_np, uv_np, out_size=out_size, mask=fg)

    # PyTorch differentiable
    rgb_t = torch.from_numpy(rgb_np).permute(2, 0, 1).unsqueeze(0).float()  # [1, 3, H, W]
    uv_t = torch.from_numpy(uv_np).permute(2, 0, 1).unsqueeze(0).float()    # [1, 2, H, W]
    mask_t = torch.from_numpy(fg.astype(np.float32)).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    out_t, wt = forward_scatter_dewarp(rgb_t, uv_t, mask_t, out_size=out_size)
    out_np = out_t[0].permute(1, 2, 0).numpy().clip(0, 255).astype(np.uint8)

    diff = (out_np.astype(np.float32) - ref.astype(np.float32)).mean()
    abs_diff = np.abs(out_np.astype(np.float32) - ref.astype(np.float32)).mean()
    coverage = (wt[0, 0] > 1e-3).float().mean().item()
    print(f"numpy ref shape: {ref.shape}, range {ref.min()}..{ref.max()}")
    print(f"torch out shape: {out_np.shape}, range {out_np.min()}..{out_np.max()}")
    print(f"mean diff (signed) : {diff:.4f}")
    print(f"mean diff (absolute): {abs_diff:.4f}")
    print(f"coverage (cells with weight): {coverage:.3f}")

    # Side-by-side
    side_by_side = np.concatenate([ref, out_np], axis=1)
    Image.fromarray(side_by_side).save("outputs/dewarp_torch_vs_numpy.png")
    print("Wrote outputs/dewarp_torch_vs_numpy.png  (numpy | torch)")

    # Gradient check: gradient of mean(out) wrt uv should be non-zero
    uv_t.requires_grad_(True)
    out_t, _ = forward_scatter_dewarp(rgb_t, uv_t, mask_t, out_size=out_size)
    out_t.mean().backward()
    print(f"uv grad mean abs: {uv_t.grad.abs().mean().item():.6e}")
    print(f"uv grad max abs : {uv_t.grad.abs().max().item():.6e}")
