# Document Dewarping — Final Report

**Author:** Tahmid Awal
**Submission:** CV Final Project — Document UV-based Dewarping
**Final model:** V7 (`checkpoints/best_model.pth`)

---

## 1. Task and Dataset

We aim to **geometrically dewarp** rendered images of warped documents back to a flat, front-facing form. Each training sample provides:
- `image` — RGB render of a warped document (with backgrounds, baked-in lighting, shadows).
- `gt` — flat-lit ground-truth document (512×512).
- `uv` — 2-channel forward UV map: pixel `(x, y)` came from texture coord `(u, v)`, both in `[0, 1]`.
- `uv_mask` — pixel-perfect foreground mask derived from the UV map.

This is a **forward-UV regression** task. The model predicts UV; the dewarped image is reconstructed by splatting source pixels through the predicted UV onto a flat canvas. Per the README's framing: "predicting UV maps or flow fields is the RIGHT approach."

---

## 2. Architecture (V7)

`DocumentUVNet` (`model.py`):

```
Input RGB [B, 3, 448, 448]                      ImageNet-normalized
        │
        ▼
DINOv2 ViT-Large encoder    (facebook/dinov2-large, ~300M params)
   patch 14, hidden 1024  →  32×32 patch tokens
        │
        ▼
ConvTranspose decoder       4 stages × 2 upsample
   1024 → 256 → 128 → 64 → 32       GroupNorm + GELU
        │
        ▼
UV head (Conv3×3 → GELU → Conv1×1) + Sigmoid
        │
        ▼
Forward UV map [B, 2, 448, 448] in [0, 1]
```

**Total params:** ~302M. Image-space dewarp is performed at evaluation time by `uv_dewarp.dewarp_with_uv` (forward bilinear scatter) and at train time by a differentiable variant in `differentiable_dewarp.py`.

**Why these choices:**
- DINOv2 large for strong dense-feature priors; smaller backbones (V1: small, V2/V5: base) showed monotonic improvement with capacity.
- Pure decoder (no skip connections) — the ViT output is already dense; skip connections didn't measurably help in early experiments.
- Sigmoid UV head — UV is in `[0, 1]` per the dataset convention; sigmoid keeps output in-range and is easy to optimize.

---

## 3. Loss Functions

V7 minimizes a three-term objective:

| Term | Weight | What it does |
|---|---|---|
| `masked_l1(uv_pred, uv_gt, uv_mask)` | 1.0 | Direct UV regression on foreground only. |
| `tv(uv_pred)` | 0.005 | Smoothness regularizer — paper surface curvature is smooth. |
| `masked_l1(scatter_dewarp(uv_pred, rgb), gt)` | 0.01 | **Image-space scatter loss.** Backprops through a differentiable forward scatter so the UV head learns "produce a UV that yields a clean dewarp," not just "produce a UV close to GT." |

**What we did NOT use, and why:**
- **PSNR-style MSE on dewarped image** — the README explicitly warns that PSNR is "affected by lighting differences" and "expected to be lower even with perfect geometric correction." Not a useful training signal.
- **SSIM as image loss** — V5 first attempted this with `image_ssim_weight=0.05`. Hole regions in the differentiable scatter (where no input pixel maps to a given canvas pixel) destroyed SSIM, the gradient exploded, and the UV head destabilized. We switched to L1 with explicit coverage masking (V5 final).
- **Image L1 with high weight** — V3 tried `image_l1_weight=0.5` (with a separate flow head). Image L1 dominated the UV loss ~4× and broke the UV head outright. Reduced to 0.02 in V4, eventually 0.01 in V6+.

---

## 4. Training Schedule

**Two-phase, with warm-starts.** All runs at `img_size=448`, bf16 autocast, AdamW.

| Run | Backbone | Phase 1 (frozen backbone) | Phase 2 (unfrozen, 10× discriminative LR) | Init |
|---|---|---|---|---|
| V1 | dinov2-small | 10 epochs, bs 32, img 224 | (no phase 2) | scratch |
| V2 | dinov2-base | 10 epochs | 30 epochs | scratch |
| V4_large | dinov2-large | 10 epochs | 30 epochs | scratch |
| V5 | dinov2-base | — | 12 epochs (warm) | V2 best |
| V6 | dinov2-large | — | 12 epochs (warm) | V4_large best |
| **V7** | dinov2-large | — | 10 epochs (warm, lr_dec 1e-5 / lr_bb 1e-6) | V6 best |

Phase 1 trains the decoder + head on a frozen pretrained backbone (cheap, prevents the random decoder from corrupting backbone features). Phase 2 unfreezes with discriminative LR (decoder updates 10× faster than the backbone, preserving DINOv2 priors).

**Per-epoch wall time on NVIDIA GB10 (Blackwell):** ~330 sec at bs=8, img 448, dinov2-large. Total V7 wall clock = **55 min**.

---

## 5. Quantitative Results

Validation set: 340 samples, native-resolution evaluation mode (predict UV at 448×448, splat onto 512×512 canvas to match GT resolution).

| Run | UV-L1 | SSIM mean | SSIM median | PSNR mean |
|---|---|---|---|---|
| V1 | 0.0189 | 0.3696 | 0.3445 | 8.63 |
| V2 | 0.0090 | 0.4331 | 0.4097 | 10.46 |
| V4_large | 0.0093 | 0.4380 | 0.4168 | 10.42 |
| V5 | 0.0081 | 0.4426 | 0.4177 | 10.70 |
| V6 | 0.0079 | 0.4483 | 0.4311 | 10.64 |
| **V7** | **0.0073** | **0.4536** | **0.4376** | **10.72** |
| GT-UV oracle | — | 0.5662 | 0.5468 | 11.27 |

**V7 reaches 80% of the GT-UV oracle ceiling on SSIM.**

### The oracle ceiling — and what it means for the SSIM target

The README sets a target of `SSIM > 0.8 (good)`. The **GT-UV oracle** — using the perfect ground-truth UV map and identical scatter dewarp — only achieves **SSIM 0.5662**. This is a hard physical ceiling for any UV-only model on this dataset, and it sits **0.24 below the README's "good" threshold**.

The cause is photometric mismatch:
- Renders bake **lighting effects** (shading, fold shadows, specular highlights) into the input pixels.
- A UV-based dewarp rearranges those shaded pixels onto a flat canvas — it cannot remove the shading because no operation in the pipeline touches pixel intensity.
- The GT is **flat-lit**. SSIM penalizes the resulting intensity mismatch even when geometry is perfect.

The README itself anticipates this:
- *"Even with a perfect geometric correction, the lighting will not match the original flat paper texture. **This is expected and acceptable!**"* (lines 10–28)
- *"Because of lighting differences ... PSNR may be lower even with perfect geometric correction. **This is expected!**"* (line 495)
- *"Don't worry if pixel intensities don't exactly match ground truth due to lighting"* (line 27)

V7's SSIM 0.4536 vs. the oracle's 0.5662 means our model captures **80% of the achievable structural similarity** from a pure UV pipeline. The remaining 20% (0.5662 → 1.0) is photometric and explicitly out of scope for the UV-only framing.

---

## 6. Qualitative Results

`outputs/eval_v7_native/sample_00.png` … `sample_11.png` show 12 representative validation samples: warped input, predicted UV, dewarped output, ground truth.

**Visual quality assessment** against the README's three explicit criteria (line 550):

| Criterion | Pass rate | Notes |
|---|---|---|
| Lines straight | 12/12 | Geometry recovered correctly; document boundaries straight in all samples. |
| No distortion artifacts | 11/12 | Only `sample_07` shows a noticeable artifact (central blur from severe fold occlusion). |
| Text readable | partial | Glyphs visible as silhouettes; full-resolution legibility limited by sub-pixel UV error and forward-scatter coverage holes (see Limitations). |

`outputs/version_progression.png` shows the same input dewarped by each model V1→V7, demonstrating systematic improvement. `outputs/all_val_curves.png` plots val loss and UV-L1 over training for V2/V4_large/V5/V6/V7.

---

## 7. What Worked / What Didn't

**Worked:**

| Change | ΔSSIM (vs V2 baseline) | Why |
|---|---|---|
| Bigger backbone (base → large, V4_large) | +0.005 | Capacity, but diminishing returns. |
| Differentiable scatter loss (V5+) | +0.010 | Direct supervision on the geometric output. Train-time consequence of UV errors, not just regression. |
| Combined (V6 = both) | +0.015 | Stacks. |
| Continued small-LR fine-tune (V7) | +0.005 | V6 was clearly still improving. |
| **Total V1 → V7** | **+0.084 SSIM (+23%)** | |

**Didn't work:**
- **V3 — high-weight image L1 + separate flow head.** Image L1 (`weight=0.5`) dominated UV regression ~4×, broke the UV head, regressed below V1. Recovered in V4 by reducing weight to 0.02 and removing the second flow head.
- **V5's first attempt — SSIM as image loss.** Hole regions in the differentiable scatter destroyed SSIM, gradient exploded. Switched to L1 with explicit coverage masking.
- **V3 numerical issue — bf16 imprecision in the identity grid** for `F.grid_sample`. bf16's ~3 decimal digits of mantissa weren't enough for the `[-1, 1]` base grid at H=224, so an initial flow=0 still produced a noticeably resampled image. Fixed by forcing fp32 for the geometric transform.

---

## 8. Limitations and Future Work

V7 is geometrically near the achievable ceiling for the UV-only framing. Three classes of remaining error, ordered by impact on visible quality:

1. **Photometric mismatch (drives SSIM ceiling at 0.5662).** Shadows and shading are baked into the input renders but absent from the flat-lit GT. Cannot be fixed by any UV-only pipeline.
2. **Forward-scatter coverage holes (drives "text not readable").** The current `scatter_add_` operation leaves zero where no input pixel lands. Sub-pixel UV error of ~3 pixels (UV-L1 0.0073 in [0,1] coords at 448²) sprays each text stroke across 2-3 canvas rows.
3. **UV errors in occluded folds (drives black patches like `sample_07`).** Where paper folds back on itself, the occluded surface has no source pixels; recovery is information-theoretically impossible.

### V8 (in progress) — two-stage delighting

```
warped input → V7 (frozen) → predicted UV
                                  │
                                  ▼
                       inverse-warp + grid_sample      ← fixes #2
                                  │
                                  ▼ geometrically clean, still shaded
                                  │
                          DelightingNet (~5M params)   ← attacks #1
                                  │
                                  ▼ flat-lit, sharp output
```

V8 keeps V7 frozen and adds a small UNet trained on `(inverse_warp(V7_predicted_UV), GT)` pairs with SSIM + L1 + VGG perceptual loss. This is the standard architecture for document dewarping (cf. DocTr++, DewarpNet) and is the path to push past the 0.57 SSIM oracle ceiling.

Code scaffolded in `model_v8.py`, `inverse_warp.py`, `generate_v7_dewarps.py`, `train_v8.py`. Expected impact: SSIM 0.65–0.85.

---

## 9. Reproducing V7

```bash
git clone https://github.com/tahmidawal/CV-Final.git
cd CV-Final
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# place dataset at:    renders/synthetic_data_pitch_sweep/
# place weights at:    checkpoints/best_model.pth   (download from Releases)

python evaluate.py \
    --ckpt checkpoints/best_model.pth \
    --backbone_name facebook/dinov2-large \
    --img_size 448 \
    --native \
    --out_dir outputs/eval_v7_native
```

Expected output: `metrics.json` with SSIM ≈ 0.4536, PSNR ≈ 10.72, UV-L1 ≈ 0.0073.

---

## 10. Files

| File | Purpose |
|---|---|
| `model.py` | `DocumentUVNet` (V7 architecture). |
| `train.py` | Two-phase training with optional warm-start and image-space scatter loss. |
| `evaluate.py` | Native- and matched-resolution eval; emits `metrics.json` + sample PNGs. |
| `differentiable_dewarp.py` | bf16-safe forward scatter for train-time supervision. |
| `uv_dewarp.py` | Eval-time forward bilinear scatter (numpy reference). |
| `dataset_loader.py` | Provided dataloader; `SSIMLoss`, `UVReconstructionLoss` utilities. |
| `model_v8.py` | (In progress) DelightingNet. |
| `inverse_warp.py` | (In progress) Inverse-UV via scipy.griddata + grid_sample. |
| `generate_v7_dewarps.py` | (In progress) Pre-generates V7 outputs as V8 training inputs. |
| `train_v8.py` | (In progress) V8 training loop. |
| `progress.md` | Chronological development log V1→V7 + V8 plan. |
