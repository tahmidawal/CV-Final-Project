"""
DocumentUVNet — Version 1.

DINOv2 ViT-S/14 encoder + naive ConvTranspose decoder + sigmoid UV head.
Predicts a 2-channel UV map in [0, 1] (forward map: input pixel -> flat texture
coord), matching the dataset's convention. Image-level reconstruction is done at
evaluation time via `uv_dewarp.dewarp_with_uv`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class DecoderBlock(nn.Module):
    """ConvTranspose2d (stride 2) -> GroupNorm -> GELU. Doubles spatial size."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.norm = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.up(x)))


def _make_base_grid(B: int, H: int, W: int, device, dtype=torch.float32) -> torch.Tensor:
    """Identity sampling grid in [-1, 1], shape [B, H, W, 2]."""
    ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1)  # [H, W, 2]
    return grid.unsqueeze(0).expand(B, -1, -1, -1).contiguous()


class DocumentUVNet(nn.Module):
    """
    Pretrained ViT encoder + simple decoder + UV head (and optional warp head).

    Args:
        backbone_name: HuggingFace model id (default: DINOv2 ViT-S/14).
        img_size:      Side length of the input crop. Must be divisible by the
                       backbone's patch_size (14 for DINOv2). 224 -> 16x16 tokens.
        with_warp:     If True, add a second 2-channel head that predicts a
                       displacement field. The forward pass then also returns
                       a reconstructed image via F.grid_sample on
                       `base_grid + flow`. The flow head's last conv is
                       zero-initialized so initial flow = 0 (identity warp),
                       and `warped` starts as a copy of `rgb`.
    """

    def __init__(
        self,
        backbone_name: str = "facebook/dinov2-small",
        img_size: int = 224,
        with_warp: bool = False,
    ):
        super().__init__()
        self.img_size = img_size
        self.with_warp = with_warp
        self.backbone = AutoModel.from_pretrained(backbone_name)
        self.embed_dim: int = self.backbone.config.hidden_size
        self.patch_size: int = self.backbone.config.patch_size
        if img_size % self.patch_size != 0:
            raise ValueError(
                f"img_size {img_size} must be divisible by patch_size {self.patch_size}"
            )
        self.grid_size: int = img_size // self.patch_size

        self.dec1 = DecoderBlock(self.embed_dim, 256)
        self.dec2 = DecoderBlock(256, 128)
        self.dec3 = DecoderBlock(128, 64)
        self.dec4 = DecoderBlock(64, 32)

        self.head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 2, kernel_size=1),
        )

        if with_warp:
            self.flow_head = nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 2, kernel_size=1),
            )
            # Zero-init the last conv: initial flow = 0 -> sampling_grid = base_grid
            # -> initial F.grid_sample returns rgb unchanged. The model has to
            # learn to deviate from identity, which is a much easier optimization
            # landscape than starting from random noise.
            nn.init.zeros_(self.flow_head[-1].weight)
            nn.init.zeros_(self.flow_head[-1].bias)

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True

    def decoder_parameters(self):
        modules = [self.dec1, self.dec2, self.dec3, self.dec4, self.head]
        if self.with_warp:
            modules.append(self.flow_head)
        for m in modules:
            yield from m.parameters()

    def _encode(self, rgb: torch.Tensor) -> torch.Tensor:
        B, _, H, W = rgb.shape
        out = self.backbone(pixel_values=rgb).last_hidden_state  # [B, 1+N, D]
        patches = out[:, 1:]
        n = patches.shape[1]
        gs = int(round(n ** 0.5))
        x = patches.transpose(1, 2).reshape(B, self.embed_dim, gs, gs)
        x = self.dec1(x)
        x = self.dec2(x)
        x = self.dec3(x)
        x = self.dec4(x)
        if x.shape[-1] != W or x.shape[-2] != H:
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        return x

    def forward(self, rgb: torch.Tensor):
        """
        rgb: [B, 3, H, W] ImageNet-normalized.
        Returns:
            with_warp=False: uv [B, 2, H, W] in [0, 1].
            with_warp=True : (uv, warped, flow) where
                             warped is F.grid_sample(rgb, base_grid + flow).
        """
        feats = self._encode(rgb)  # [B, 32, H, W]
        uv = torch.sigmoid(self.head(feats))  # [B, 2, H, W] in [0, 1]

        if not self.with_warp:
            return uv

        flow = self.flow_head(feats)  # [B, 2, H, W], may be bf16 under autocast
        B, _, H, W = rgb.shape
        # Force fp32 for the geometric transform so the identity grid is exact.
        # bf16 has only ~3 decimal digits of mantissa, which makes the [-1,1]
        # base grid (steps of ~0.009 at H=224) imprecise enough that an
        # initial flow=0 still produces a noticeably resampled image.
        flow_f = flow.float()
        rgb_f = rgb.float()
        base = _make_base_grid(B, H, W, rgb.device, dtype=torch.float32)
        sampling_grid = base + flow_f.permute(0, 2, 3, 1)
        warped = F.grid_sample(
            rgb_f,
            sampling_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return uv, warped, flow


if __name__ == "__main__":
    # Quick shape check.
    for with_warp in (False, True):
        m = DocumentUVNet(img_size=224, with_warp=with_warp)
        n = sum(p.numel() for p in m.parameters())
        x = torch.randn(2, 3, 224, 224)
        y = m(x)
        if with_warp:
            uv, warped, flow = y
            print(f"with_warp={with_warp}  params={n/1e6:.1f}M")
            print(f"  uv     {tuple(uv.shape)} min/max {uv.min().item():.3f} {uv.max().item():.3f}")
            print(f"  warped {tuple(warped.shape)} (initial = identity copy of input)")
            print(f"  flow   {tuple(flow.shape)} initial mean abs {flow.abs().mean().item():.4f}")
            # Verify initial warped == rgb (identity warp)
            ident_diff = (warped - x).abs().max().item()
            print(f"  initial |warped - rgb| max = {ident_diff:.6f} (should be ~0)")
        else:
            print(f"with_warp={with_warp}  params={n/1e6:.1f}M  uv {tuple(y.shape)}")
