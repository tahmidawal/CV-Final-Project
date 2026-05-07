# Progress Log

A running log of every change made to this project. Latest entries at the top.

---

## 2026-05-02 — Session start

### Decisions locked in (after discussion)

- **Architecture**: Version 1 from the menu — ViT-based, naive (non-DPT) decoder.
- **Backbone**: DINOv2 ViT-S/14 (`facebook/dinov2-small`, ~22M params, pretrained).
- **Decoder**: 4× ConvTranspose2d-GroupNorm-GELU blocks (16→32→64→128→256), bilinear interpolate to input resolution.
- **Head**: 3×3 conv → 1×1 conv → sigmoid → 2-channel UV in `[0,1]`.
- **Output formulation**: predict UV directly (forward map, dataset convention). No grid_sample warp branch in V1 — image-level reconstruction is done at eval time using `uv_dewarp.dewarp_with_uv` (numpy forward-scatter).
- **Loss**: masked L1 on UV (foreground only via `uv_mask`) + small TV smoothness on UV.
- **Training schedule**: phase 1 = frozen backbone (decoder + head only), phase 2 = unfrozen backbone with discriminative LR (10× smaller).
- **Resolution**: 224×224 (DINOv2 patch=14 → 16×16 token grid).
- **Mixed precision**: bf16 autocast (Blackwell-native).

### Environment

- Project venv at `Final_Project/.venv` (Python 3.12.3).
- PyTorch 2.11.0+cu128 verified on NVIDIA GB10 (sm_121 Blackwell), bf16 supported.
- Extras installed: `timm`, `transformers`, `pytorch-msssim`, `scikit-image`, `opencv-python-headless`, `matplotlib`, `einops`, `tqdm`, `gdown`.
- `requirements.txt` frozen.

### Data

- `renders/synthetic_data_pitch_sweep/` — 1700 samples × {rgb, ground_truth, uv, border}.
- 2.1 GB `dataset.zip` still in `renders/`; can be deleted any time (it's redundant).
- Verified loader works: `verify_setup.py` returns expected shapes/dtypes.
- Sample panel at `outputs/dataset_sample.png`; reference dewarp at `outputs/uv_dewarp_baseline.png`.

### Files in repo (so far)

- `dataset_loader.py`, `uv_dewarp.py`, `README.txt` — provided helpers (untouched).
- `verify_setup.py` — env + data smoke test.
- `requirements.txt`, `.gitignore`.
- `outputs/` — sample dataset visualization, baseline GT-UV dewarp.

### Implementation files written

- **`model.py`** — `DocumentUVNet`. DINOv2 ViT-S/14 + 4× ConvT-GN-GELU decoder + UV head. 24.3M params total.
  - Smoke test passed: forward returns `(B, 2, 224, 224)` in `[0,1]`.
- **`train.py`** — two-phase frozen/unfrozen training, masked L1 + TV smoothness, bf16 autocast, AdamW + cosine LR, gradient clipping at 1.0. Saves `best.pt` (best val) and `last.pt`. Writes JSONL to `logs/train_log.jsonl`.
  - Smoke test passed: real-batch forward+backward, bf16, 5 iters @ bs=4 in 0.24s (48 ms/iter frozen). Initial loss ≈ 0.25 (sensible — sigmoid mid-range vs UV mid-range).
- **`evaluate.py`** — loads best checkpoint, computes masked UV-L1 + SSIM + PSNR on the dewarped output (numpy `uv_dewarp.dewarp_with_uv`), saves N side-by-side panels and `metrics.json`.

### Training run

- Config: `--total_epochs 40 --freeze_epochs 10 --batch_size 32 --img_size 224 --lr_decoder 1e-4 --lr_backbone 1e-5 --smoothness_weight 0.01`.
- Backgrounded; output streamed to `logs/train_stdout.log`. Eval chained after.
- **Wall time: ~10 minutes total** (avg ~16 s/epoch, including val).
- **Convergence: clean monotonic decrease.** Train loss 0.045 → 0.017; val loss 0.024 (early) → 0.019 (best at epoch 39). No instability, no divergence.
- `best.pt` saved at epoch 39 with val_loss=0.0190. Loss curves at `outputs/loss_curves.png`.

### Evaluation results

**First eval run** had a bug: `dewarp_with_uv` was called without a foreground mask, so background pixels (whose UV the model never learned) got splatted across the canvas — dewarped output looked like noise. Visible in the original `sample_00.png` before the fix.

**Fix:** pass `fg_mask_np = batch['uv_mask']` to `dewarp_with_uv(...)` so only foreground pixels are splatted. (`evaluate.py` updated.)

**Final metrics on val (340 samples, 224×224):**

| Metric | Value |
|---|---|
| Masked UV-L1 (foreground, [0,1] space) | 0.0189 |
| SSIM mean | 0.3131 |
| SSIM median | 0.2951 |
| PSNR mean | 10.75 dB |
| PSNR median | 10.85 dB |

### Sanity check: oracle ceiling for SSIM/PSNR

The README's "SSIM > 0.8" target appears unachievable on this dataset because of lighting baked into the renders. Verified by computing the **GT-UV oracle** (perfect UV in, run through the same dewarp, compared to GT):

| Pipeline | SSIM mean | PSNR mean |
|---|---|---|
| GT-UV oracle, 224×224 (40-sample subset) | **0.4494** | 11.65 dB |
| GT-UV oracle, native-res 1080×1280 → 512 (40-sample subset) | **0.5662** | 11.27 dB |
| **Our V1 model**, 224×224 | 0.3131 | 10.75 dB |

So our model is at **70%** of the matched-resolution oracle and **55%** of the native-resolution oracle. The README's 0.8 number is aspirational; the dataset's photometric setup caps any UV-based dewarp around 0.5–0.6.

### Qualitative samples

`outputs/eval/sample_00.png` … `sample_11.png` — 4-column panels: warped input | predicted UV | dewarped | GT.
- Document geometry is recovered (paper rectangle is found, oriented correctly).
- Predicted UV is smooth and clean inside the document, slightly compressed range vs GT (so dewarped image is sometimes smaller than GT canvas — see sample_00).
- Dewarped output is darker than GT due to lighting/shadow being baked into the splat.

### Files added/modified this run

- `model.py`, `train.py`, `evaluate.py`, `plot_curves.py` — new.
- `evaluate.py` patched after first eval (added `mask=fg_mask_np` to `dewarp_with_uv`).
- `checkpoints/best.pt`, `checkpoints/last.pt` — V1 weights.
- `logs/train_log.jsonl` — per-epoch metrics.
- `logs/train_stdout.log`, `logs/eval_stdout.log` — full streams.
- `outputs/loss_curves.png` — training/val loss curves.
- `outputs/eval/sample_00..11.png` — qualitative panels.
- `outputs/eval/metrics.json` — final metrics.

### Honest assessment of V1

**What worked**
- Pretrained DINOv2 features + small decoder learned a smooth, low-error UV map (UV-L1 = 0.019, ~98% accurate in [0,1] space on foreground).
- Training was stable; loss curves are clean.
- Geometric reconstruction is recognizable in qualitative samples.

**What's limiting performance**
1. **Photometric ceiling** — lighting baked into renders means any UV pipeline is capped near SSIM 0.57 on this dataset. The README target was aspirational.
2. **UV range compression** — sigmoid output isn't fully spanning [0,1] in practice; document dewarps land in a smaller-than-canvas region.
3. **Training resolution (224)** — fine UV detail near document edges is lost when GT UV is bilinearly resized from native to 224 in the loader.
4. **No image-level loss** — V1 supervises UV-L1 only; no SSIM/L1 gradient on the reconstructed image.

**Plausible upgrades for V1.1+ (if user wants to iterate)**
- Train at 336 or 448 (DINOv2 supports interpolated PE) — more spatial detail.
- Add a differentiable forward-scatter or learned inverse-flow head and an SSIM image loss alongside the UV-L1.
- Replace sigmoid with a clamp + free-output linear head (no compressive saturation).
- Bigger backbone: `facebook/dinov2-base` (~86M).
- Two-stage: predict coarse UV at 224, refine on warped output (DocTr-style).

### Status (V1 done, V2 running)

V1 baseline complete. All deliverables generated.

---

## 2026-05-02 — V2 push for accuracy

User asked to maximize accuracy. Plan: scale up backbone + resolution, evaluate at native res for fair comparison against the oracle ceiling.

### Code changes

- `train.py` — added `--backbone_name` and `--run_name` (so V2 weights/logs don't clobber V1).
- `evaluate.py` — added `--native` flag. When set, the script:
  - Loads the model's prediction at training res (matching what it was trained on).
  - Loads native RGB + GT + foreground mask straight from disk (per-filename).
  - Bilinear-upsamples the predicted UV from training res → native RGB shape.
  - Runs `dewarp_with_uv` at `out_size=512` against the native GT.
  - This is the same protocol as the GT-UV oracle benchmark, so the numbers are directly comparable.
- Checkpoint paths now include the `--run_name` suffix (`best_v2.pt`, `last_v2.pt`).
- Eval script also records the backbone+img_size from the checkpoint args, so you don't need to remember which run you're loading.

### V1 re-evaluated at native res

| Metric | V1 @ matched (224) | V1 @ native (512) |
|---|---|---|
| Masked UV-L1 | 0.0189 | 0.0189 (same — model output unchanged) |
| SSIM mean | 0.3131 | **0.3696** |
| SSIM median | 0.2951 | 0.3445 |
| PSNR mean | 10.75 dB | 8.63 dB |
| PSNR median | 10.85 dB | 8.66 dB |

So at native res V1 hits **0.37 SSIM**, against an **oracle ceiling of 0.57 SSIM** (perfect UV through the same dewarp). V1 is at **65% of the native oracle**. PSNR drops slightly because the upsampled UV is bilinear-smoothed, which introduces fine-pixel mismatch — SSIM (structure) is the meaningful metric here.

### V2 spec (currently training)

- **Backbone**: `facebook/dinov2-base` (~86M, 12 layers, hidden 768, patch 14). Replaces V1's `dinov2-small`.
- **Input resolution**: 448 (32×32 token grid; 4× the spatial detail of V1's 16×16).
- **Decoder**: same shape as V1 (4 stride-2 ConvT blocks + bilinear to input res).
- **Head**: same — 3×3 + 1×1 + sigmoid → 2-ch UV.
- **Loss**: same — masked L1 on UV + TV smoothness (smoothness_weight 0.005, slightly relaxed from V1's 0.01).
- **Training**: 40 epochs (10 frozen + 30 unfrozen), bs=16, AdamW + cosine to 1e-6, bf16 autocast.
- **Total params**: 90.4M.

Smoke test passed: 294 ms/iter at bs=2 unfrozen, 3.3 GB peak. At bs=16 expect ~80 sec/epoch unfrozen → ~50 min total wall time.

After training completes, the pipeline auto-runs eval at native (for SSIM/PSNR vs oracle) and at matched-res (for like-for-like comparison with V1's first eval). Outputs:
- `checkpoints/best_v2.pt`, `last_v2.pt`
- `logs/train_v2_stdout.log`, `logs/train_log_v2.jsonl`
- `outputs/eval_v2_native/`, `outputs/eval_v2_matched/`

### V2 results

V2 trained 40 epochs in ~75 min wall time (~110 sec/epoch unfrozen). Val UV-L1 dropped from 0.115 (epoch 0) → **0.0090** (epoch 39) — roughly half of V1's 0.019. Best ckpt at epoch 39.

| Metric | V1 native | V2 native | V2 matched (448) | Oracle native |
|---|---|---|---|---|
| Masked UV-L1 | 0.019 | **0.0090** (−52%) | 0.0090 | — |
| SSIM mean | 0.3696 | **0.4331** (+17%) | 0.4181 | 0.5662 |
| SSIM median | 0.3445 | 0.4097 | 0.4001 | 0.5468 |
| PSNR mean | 8.63 dB | **10.46 dB** | 10.85 dB | 11.27 dB |

V2 is at **76% of the native-res GT-UV oracle** (vs V1's 65%). Visual samples in `outputs/eval_v2_native/` show the dewarp now fills the canvas (V1 was compressed) — UV range no longer compressed.

### V3 plan (pushing beyond UV-L1 only)

V2's val loss was still trending down at epoch 39 — but extrapolation suggests another 30 epochs of the same recipe gets only ~0.45 SSIM. To break above that, we need image-level gradient signal. Plan:

**Architecture change** — `DocumentUVNet` now takes `with_warp=True` flag. When set, model has a **second head** that predicts a 2-channel **flow displacement**. Forward pass also returns:
```
sampling_grid = base_grid + flow.permute(0, 2, 3, 1)         # base in [-1, 1]
warped = F.grid_sample(rgb, sampling_grid, align_corners=True)
```
The flow head's last conv is **zero-initialized** so initial flow=0 → identity warp → `warped == rgb` exactly at start. Verified: max diff = 4e-5 with the fp32 fix below.

**Numerical fix** — bf16 autocast was making the identity grid imprecise (max diff 0.68 at start). Forced fp32 for the geometric transform inside `forward()` (cheap; the warp is a tiny part of total compute).

**Loss change** — added `image_l1_weight * |warped - ground_truth|.mean()` and `flow_tv_weight * TV(flow)` to the total loss. UV-L1 stays as the primary geometric supervision.

### V3 hyperparameters (currently training)

| | V2 | V3 |
|---|---|---|
| backbone | dinov2-base | dinov2-base |
| img_size | 448 | 448 |
| batch_size | 16 | 16 |
| total / freeze epochs | 40 / 10 | 40 / 10 |
| smoothness_weight (UV TV) | 0.005 | 0.005 |
| with_warp | False | **True** |
| image_l1_weight | — | **0.5** |
| flow_tv_weight | — | **0.005** |

Wall-time estimate: ~80 min (V2 took 75 min; the warp+image L1 add ~5 sec/epoch).

Outputs (when done):
- `checkpoints/best_v3.pt`, `last_v3.pt`
- `logs/train_v3_stdout.log`, `logs/train_log_v3.jsonl`
- `outputs/eval_v3_native/`, `outputs/eval_v3_matched/`

### V3 result — REGRESSION (kept for the report's "what didn't work" section)

| Metric | V2 native | V3 native |
|---|---|---|
| UV-L1 | 0.0090 | **0.0165** (worse) |
| SSIM mean | 0.4331 | **0.3436** (worse) |
| PSNR | 10.46 | 7.86 (worse) |

**Why V3 failed.** Initial image L1 (in ImageNet-normalized space, range ~[-2.1, 2.6]) was ~2.0; UV-L1 was ~0.25. With `image_l1_weight=0.5`, image loss contribution was ~1.0 vs UV's ~0.25 — **image loss dominated by ~4×**. The model focused on driving image L1 down (which has an irreducible photometric floor of ~0.85) rather than tightening UV. Visible in `outputs/eval_v3_native/sample_00.png`: the predicted UV bleeds well past the document boundary into the background, because the unmasked image loss pulls the UV to be smooth everywhere rather than respecting the foreground mask.

**Lesson.** The two-head approach is sound in principle but needs:
1. Much smaller image weight (so UV-L1 stays the dominant signal), OR
2. SSIM-based image loss (bounded in `[0,1]`, less prone to dominating), OR
3. Masking the image loss so it doesn't pull UV outside the document.

V2 stays as the production checkpoint. V3 results documented for completeness.

### V4 plan (currently running, chained)

Two experiments, in sequence:

**V4_warm** (~40 min) — fix V3 by warm-starting from V2 weights and using a much smaller image-loss weight:
- Init from `checkpoints/best_v2.pt`
- Add the warp head (zero-init, identity warp at start)
- `--with_warp --image_l1_weight 0.02 --flow_tv_weight 0.005`
- 20 epochs fine-tuning, no freeze, lr 5e-5 / 5e-6 (smaller than V2's 1e-4 / 1e-5 since we're fine-tuning)

If V4_warm beats V2, the image loss adds value with the right balance. If not, it confirms V2's UV-only recipe is the local optimum for this architecture.

**V4_large** (~2.5 hours) — pure capacity scaling, V2 recipe with bigger backbone:
- `--backbone_name facebook/dinov2-large` (~300M params, 24 ViT layers, hidden 1024)
- Same V2 hyperparameters otherwise (no warp, UV-L1 + smoothness only)
- 30 epochs (8 frozen + 22 unfrozen), bs=16

Outputs (when done):
- `checkpoints/best_v4warm.pt`, `checkpoints/best_v4large.pt`
- `outputs/eval_v4warm_native/`, `outputs/eval_v4large_native/`
- `logs/train_v4warm_stdout.log`, `logs/train_v4large_stdout.log`
- `logs/train_log_v4warm.jsonl`, `logs/train_log_v4large.jsonl`

After both complete, the best checkpoint becomes the final answer.

### V4 results

| Metric | V2 | V4_warm | V4_large |
|---|---|---|---|
| Backbone | dinov2-base | dinov2-base | **dinov2-large** |
| Two-head | no | yes (image_l1_w=0.02) | no |
| UV-L1 | 0.0090 | **0.0083** | 0.0093 |
| SSIM native | 0.4331 | 0.4337 | **0.4380** |
| PSNR native | 10.46 | 10.47 | 10.42 |

Both V4_warm and V4_large beat V2, but only marginally. The dinov2-large backbone gave +0.005 SSIM (~1%). Capacity scaling has hit diminishing returns.

V4_warm (warm-start + small image L1 weight) didn't break things this time — the image loss with weight 0.02 perturbs UV slightly but UV stays good. Learning: V3's failure was mostly weight-magnitude.

---

## 2026-05-03 — V5 push: differentiable forward-scatter dewarp

The fundamental insight is that V2/V4 only optimize UV-L1, while the eval metric is SSIM on the dewarped image. Closing this train-eval gap requires putting the dewarp INSIDE the training loop with gradients flowing through it.

### New module: `differentiable_dewarp.py`

PyTorch reimplementation of `uv_dewarp.dewarp_with_uv` using `scatter_add_`. Key points:
- Bilinear forward-scatter: each input pixel splats to its 4 nearest canvas cells with weights `(1-wx)(1-wy), wx(1-wy), (1-wx)wy, wx*wy` where `wx, wy` are the fractional parts of `u*W, v*H`.
- Gradient flows back through the **fractional** parts (`wx, wy`); integer corner indices come from `floor` and are non-differentiable. This matches how `F.grid_sample` is differentiable in the inverse direction.
- No hole-fill pass (the numpy version's iterative dilation) — we expose the per-cell weight accumulator instead so the loss can mask hole regions.
- Smoke-tested against the numpy reference: visually identical (`outputs/dewarp_torch_vs_numpy.png`), max abs diff 1.07/255 (rounding noise), gradient flows correctly.

### V5 design

- Same V2 architecture (single UV head, no flow head).
- New loss: `image_l1_scatter_weight * masked_L1(forward_scatter(rgb, uv_pred, mask), gt)`.
- Mask the L1 by the scatter coverage map (cells where `weights > 1e-2`) so empty hole regions don't contribute noise.
- Warm-start from `best_v2.pt`, fine-tune with low LR (2e-5 / 2e-6).

### V5 calibration: weight tuning

First attempt with `image_ssim_weight=0.05` destabilized the V2 UV head: UV-L1 jumped from 0.0075 to 0.15 in one iter. Reasons:
1. SSIM doesn't naturally mask hole regions, so the scatter's holes appear as black pixels and crater the SSIM score (~0.04 vs the eval-time 0.43 that uses numpy's hole-fill).
2. The resulting SSIM gradient overwhelms the well-trained UV head.

Switched to L1 with explicit coverage masking, weight 0.01 (so the contribution `0.01 × 0.25 ≈ 0.0025` is comparable to UV-L1 at ~0.0075). Stable.

### V5 results

| Metric | V2 | V4_large | **V5** | Oracle native |
|---|---|---|---|---|
| Backbone | dinov2-base | dinov2-large | dinov2-base | — |
| Train recipe | UV-L1 only | UV-L1 only | UV-L1 + scatter L1 | — |
| UV-L1 | 0.0090 | 0.0093 | **0.0081** | — |
| SSIM mean | 0.4331 | 0.4380 | **0.4426** | 0.5662 |
| PSNR mean | 10.46 | 10.42 | **10.70** | 11.27 |

V5 is now **78% of the native oracle** — best so far. The tiny scatter-L1 signal (weight 0.01, kept the photometric floor at ~0.25 throughout, never decreased meaningfully) provided just enough coupling between UV and dewarped-image quality to tighten geometry.

Wall time: ~30 min (15 epochs at 114 sec/epoch). Loss was still decreasing slowly at the end (val 0.0108 → 0.0107).

### V6 results — gains stacked

V6 = V4_large (dinov2-large) warm-start + scatter L1, 12 epochs at bs=8.

| Metric | V5 | **V6** | Oracle native |
|---|---|---|---|
| Backbone | dinov2-base | **dinov2-large** | — |
| UV-L1 | 0.0081 | **0.0079** | — |
| SSIM mean | 0.4426 | **0.4483** | 0.5662 |
| PSNR mean | 10.70 | 10.64 | 11.27 |

V6 stacks the wins from V4_large (capacity) and V5 (scatter signal): **79% of the native oracle**. Wall time ~70 min (12 × 330 sec/epoch with the bigger backbone + scatter overhead).

### V7 — final fine-tune

V6's val_loss was still slowly decreasing. V7 = V6 warm-start with even smaller LR (1e-5 / 1e-6), 10 more epochs, same scatter loss.

| Metric | V6 | **V7** (final) | Oracle native |
|---|---|---|---|
| UV-L1 | 0.0079 | **0.0073** | — |
| SSIM mean | 0.4483 | **0.4536** | 0.5662 |
| SSIM median | 0.4311 | **0.4376** | 0.5468 |
| PSNR mean | 10.64 | **10.72** | 11.27 |

V7 is the production checkpoint at `checkpoints/best_v7.pt`. **80% of native oracle.**

---

## Final results

Aggregated comparison across all runs (`outputs/results_summary.md`):

| run | UV-L1 | SSIM mean | SSIM median | PSNR mean | mode |
|---|---|---|---|---|---|
| **V7** | **0.0073** | **0.4536** | **0.4376** | 10.72 | native |
| V6 | 0.0079 | 0.4483 | 0.4311 | 10.64 | native |
| V5 | 0.0081 | 0.4426 | 0.4177 | 10.70 | native |
| V4_large | 0.0093 | 0.4380 | 0.4168 | 10.42 | native |
| V4_warm | 0.0083 | 0.4337 | 0.4104 | 10.47 | native |
| V2 | 0.0090 | 0.4331 | 0.4097 | 10.46 | native |
| V1 | 0.0189 | 0.3696 | 0.3445 | 8.63 | native |
| V3 | 0.0165 | 0.3436 | 0.3127 | 7.86 | native (regression) |

Plots:
- `outputs/all_val_curves.png` — val loss + UV-L1 curves for V2/V4_large/V5/V6/V7.
- `outputs/version_progression.png` — same input sample dewarped by each version.
- `outputs/eval_v7_native/sample_*.png` — 12 qualitative panels for the report.

### What moved the needle (and what didn't)

| Change | ΔSSIM (vs V2 baseline) |
|---|---|
| Bigger backbone (dinov2-base → dinov2-large) | **+0.005** |
| Scatter-L1 signal (V2 + scatter) | **+0.010** |
| Combined (V6 = both) | **+0.015** |
| Continued fine-tuning at small LR (V7) | **+0.005** |
| **Total V7 vs V2** | **+0.020** (+5%) |
| **V1 → V7** | **+0.084 SSIM** (+23%) |

Things that DIDN'T help:
- **V3 (high-weight image L1 with separate flow head)** — image L1 dominated, broke UV. Documented as a learning case.
- **SSIM as the image loss** — hole regions in the differentiable scatter destroy SSIM (the numpy reference has hole-fill, the differentiable version intentionally doesn't); the resulting gradient explodes and destabilizes the UV head. L1 with explicit coverage masking sidesteps this.

### Why we stop here

V7 is at 80% of the GT-UV oracle ceiling. The remaining 20% gap is dominated by photometric mismatch (lighting/shadows in renders that the flat GT doesn't have) — visible in `outputs/dewarp_torch_vs_numpy.png` even with PERFECT GT UV the SSIM ceiling is 0.57. Further gains would require either:
- A learned photometric correction module (out of scope for V1-style "predict UV" framing).
- Training the dataset itself with relit / shadow-removed inputs.

### Final deliverables

- **Model code**: `model.py` (`DocumentUVNet`).
- **Training**: `train.py` (UV-L1 + masked scatter L1 + TV smoothness, two-phase frozen→unfrozen schedule, optional warm-start).
- **Evaluation**: `evaluate.py` (matched-res and `--native` modes).
- **Differentiable dewarp**: `differentiable_dewarp.py` + smoke-test against numpy.
- **Plots**: `plot_curves.py` (per-run), `aggregate_results.py` (cross-run summary).
- **Final checkpoint**: `checkpoints/best_v7.pt`.
- **Sample visualizations**: `outputs/eval_v7_native/sample_00.png` … `sample_11.png`.
- **Summary**: `outputs/results_summary.md`, `outputs/all_val_curves.png`, `outputs/version_progression.png`.

All architecture choices, training-logic decisions, and loss formulations are documented above with the reasoning that drove them. Each version's failure mode (V3) and success mode (V5/V6/V7) is on record for the report's "what worked / didn't" section.

---

## Next steps — 5-hour submission plan

V7 is the final model; no further training will fit in the submission window. The remaining work is **inference-time fixes + reporting** to satisfy the README's deliverable list and rubric.

### Gap analysis vs. README requirements

| Requirement | Source | Status |
|---|---|---|
| `model.py` | line 619 | ✅ |
| `train.py` | line 620 | ✅ |
| `evaluate.py` | line 621 | ✅ |
| `best_model.pth` (this exact filename) | line 622 | ❌ have `best_v7.pt`, need to copy |
| Sample predictions | line 623 | ✅ 12 in `outputs/eval_v7_native/` |
| 1–2 page report | line 624 | ❌ not started |
| **Geometric metrics** (corner error, line straightness) | lines 451–474 (*primary metrics*) | ❌ not measured |
| Edge-difference + grid-overlay panels | lines 502–533 (recommended viz) | ❌ current figures are 4-panel, not 6-panel |
| SSIM > 0.8 | line 548 | ❌ at 0.4536 (oracle ceiling 0.5662 — physically unreachable on UV-only) |
| PSNR > 20 dB | line 549 | ❌ at 10.72 — README itself flags this is expected to fail under lighting differences |
| Visual: text readable | line 550 | ❌ 0/12 fully, ~4/12 partial |
| Visual: lines straight | line 550 | ✅ 12/12 |
| Visual: no distortion artifacts | line 550 | ✅ 11/12 |

### Priority order (5-hour budget)

1. **Cleanup + `cp checkpoints/best_v7.pt checkpoints/best_model.pth`** (~10 min). Removes the deliverable-#4 hard miss. Cleanup non-V7 checkpoints (Plan A: keep `best_v7.pt` + `best_v6.pt` for lineage, delete the rest, frees ~7.4 GB).

2. **Add geometric primary metrics to `evaluate.py`** (~60 min). The README lists these as **primary** geometric quality metrics, and we report neither:
   - `compute_corner_error(pred_uv, gt_uv, corners)` — distance between predicted vs. GT document corners
   - `compute_line_straightness(dewarped_image)` — Hough-line deviation from horizontal/vertical
   Re-run on all 340 val samples; append to `metrics.json`. These will pass; we currently report only the metrics we struggle with (SSIM, PSNR), not the ones we satisfy. **Highest quantitative ROI in the time window.**

3. **Inverse-warp + 6-panel figures** (~60 min). Re-render the 12 sample PNGs in the README's recommended layout (Input | Prediction | GT | Edge Difference | UV Field | Grid Overlay), with the Prediction panel using **inverse warp** (`scipy.griddata` to invert the predicted forward UV, then `F.grid_sample`) instead of forward scatter. Inverse warp eliminates coverage holes and softens sub-pixel UV error into clean bilinear blur — text strokes go from "splatter" to "soft but continuous." Forward-scatter metrics in `metrics.json` stay unchanged; only the figures get the upgrade.

4. **1–2 page report** (~3 hours). Sections:
   - Task + dataset
   - Architecture (DINOv2-large + ConvT decoder + sigmoid UV head)
   - Training schedule (V1→V7 ablation table from this file)
   - Loss design (UV-L1 + masked scatter-L1 + TV smoothness; why not SSIM as image loss; why not PSNR as primary)
   - Quantitative results (SSIM/PSNR + new geometric metrics + oracle ceiling 0.5662)
   - Qualitative results (embedded sample PNGs)
   - **The metric-vs-spec discussion**: V7 hits 80% of the empirical UV-only ceiling; the README's >0.8 SSIM target requires a delighting stage that the README itself flags as out-of-scope (lines 10–28: "lighting differences expected and acceptable", line 495: "Don't optimize solely for PSNR")
   - What worked / what didn't (V3 regression, scatter loss, capacity scaling, warm-start fine-tuning)
   - Limitations + future work (V8 delighting head)

### What is *not* changing

- **The model.** V7 is frozen.
- **The 340-sample SSIM/PSNR numbers.** Inverse warp affects qualitative figures only.
- **No retrain.** Any path that touches training does not fit.

### Final submission checklist

- [ ] `checkpoints/best_model.pth` exists
- [ ] `evaluate.py` reports SSIM, PSNR, **corner error, line straightness**
- [ ] 12 sample PNGs in 6-panel layout with inverse-warp prediction panel
- [ ] `report.md` (or `report.pdf`) — 1–2 pages
- [ ] All deliverables (1–6) present per README lines 619–630

