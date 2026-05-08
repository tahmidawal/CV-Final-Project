"""
Inverse-warp dewarping for the V8 pipeline.

Forward UV (what V7 predicts):  input pixel (i, j) -> texture coord (u, v)
Inverse UV (what we want here): texture coord (u, v) -> input pixel (i, j)

The advantage of inverse warp over forward scatter:
  - Every output pixel is filled (no coverage holes).
  - Sub-pixel UV error becomes clean bilinear blur (single-pixel softening)
    instead of splatter across 2-3 rows of canvas.
  - Strokes stay continuous -> text legible.

Implementation: scipy.griddata to invert the forward UV -> a grid for
F.grid_sample. Slow (~5-10s per sample on CPU) but only run at
preprocessing time / inference time, never inside the training loop.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import griddata


@torch.no_grad()
def invert_forward_uv(
    forward_uv: np.ndarray,
    fg_mask: np.ndarray,
    canvas_size: Tuple[int, int] = (448, 448),
) -> np.ndarray:
    """
    forward_uv: [H, W, 2] in [0, 1]. forward_uv[i, j] = (u, v) of source pixel (i, j).
    fg_mask:    [H, W] bool. Only foreground pixels carry a valid UV.
    Returns:    [Hc, Wc, 2] sampling grid in [-1, 1] suitable for F.grid_sample
                (canvas pixel -> source pixel coordinate, normalized).
    """
    H, W = forward_uv.shape[:2]
    Hc, Wc = canvas_size

    ys, xs = np.where(fg_mask)
    if len(ys) == 0:
        return np.zeros((Hc, Wc, 2), dtype=np.float32)

    uvs = forward_uv[ys, xs]  # [N, 2] in [0, 1]
    src_xy = np.stack(
        [
            (xs.astype(np.float32) / max(W - 1, 1)) * 2.0 - 1.0,
            (ys.astype(np.float32) / max(H - 1, 1)) * 2.0 - 1.0,
        ],
        axis=-1,
    )  # [N, 2] in [-1, 1]

    grid_u = np.linspace(0.0, 1.0, Wc)
    grid_v = np.linspace(0.0, 1.0, Hc)
    Uq, Vq = np.meshgrid(grid_u, grid_v)
    query = np.stack([Uq, Vq], axis=-1).reshape(-1, 2)

    sampling_xy = griddata(
        uvs, src_xy, query, method="linear", fill_value=-2.0
    ).reshape(Hc, Wc, 2)

    return sampling_xy.astype(np.float32)


@torch.no_grad()
def inverse_warp_image(
    rgb: torch.Tensor, sampling_grid: np.ndarray
) -> torch.Tensor:
    """
    rgb: [3, H, W] in [0, 1].
    sampling_grid: [Hc, Wc, 2] in [-1, 1], from invert_forward_uv.
    Returns: [3, Hc, Wc] dewarped via F.grid_sample.
    """
    grid = torch.from_numpy(sampling_grid).unsqueeze(0)
    out = F.grid_sample(
        rgb.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return out.squeeze(0)
