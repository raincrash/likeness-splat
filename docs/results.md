# Results

## Current pipeline (likeness-capture datasets)

Held-out scores (full 512 px frame on black, and inside the face landmarks' hull), Apple M5 Pro:

| Dataset | Steps | Gaussians | PSNR | SSIM | LPIPS | Face PSNR | Face SSIM | Face LPIPS |
|---|---|---|---|---|---|---|---|---|
| INSTA `person_0004`, last 350 frames held out | 30k | 299k | 24.54 | 0.896 | 0.113 | 30.95 | 0.867 | 0.088 |
| same | 60k | 399k | 24.60 | 0.895 | 0.113 | 31.00 | 0.868 | 0.086 |
| Upper-body video (90 s), 30 frames held out | 30k | 300k | 31.46 | 0.946 | 0.040 | 27.67 | 0.863 | 0.076 |

Scores are computed with [likeness-metrics](https://github.com/raincrash/likeness-metrics) (PSNR, SSIM,
LPIPS-VGG). Face PSNR 95% bootstrap intervals over the held-out frames: INSTA 60k 30.81–31.18 dB,
upper-body 26.98–28.31 dB (30 frames, so wider).

Doubling training to 60k steps changes the scores by about seed-to-seed noise (±0.05 dB), so the default stays
at 30k; the remaining error is tracking (gaze, mouth shapes), not training length. On the upper-body capture,
capture-side variants (SAM 2.1 Large and ViTMatte-B, no tracker smoothing, the Mip filter) were all within
noise at 6k steps, and per-frame camera refinement was worse (face PSNR 25.5 vs 27.8 dB).

<p align="center">
  <img src="images/insta-held-out.jpg" width="100%" alt="Four held-out INSTA frames (top) and the 60k-step avatar's renders (bottom)" />
</p>
<p align="center"><sub>INSTA, last-350 test frames (top) and the 60k-step avatar's renders (bottom).</sub></p>

## Earlier browser capture

The tables below were measured with the earlier browser capture (since replaced by likeness-capture), on an Apple
M5 Pro (48 GB). Every tenth frame of a dataset is held out; held-out frames are
unseen combinations of expression and head pose. PSNR and SSIM are computed on the full 512×512 frame
over black.

### Summary

| Avatar | Gaussians | Training | Held-out PSNR | SSIM |
|---|---|---|---|---|
| Real: INSTA `person_0004`, tracked by likeness (best) | 299k | 30000 steps, 44 min | **27.16 dB** | **0.922** |
| Real: same, `--quick` (6000 steps) | 89k | 7 min | 26.6 dB | 0.917 |
| Synthetic, ground-truth cameras and weights | 89k | 6000 steps, 125 s | 34.3 dB | 0.985 |

The best INSTA avatar scores LPIPS-VGG 0.083 and 26.4 dB at 2× zoom.

| Viewer, 1890×1292 | 137k Gaussians | 172k Gaussians | 299k Gaussians |
|---|---|---|---|
| CPU per tracked frame (mesh and triangle frames) | 1.5 ms | 2.2 ms | 2.4 ms |
| Full update: pose, re-sort, render | 3.4 ms | 5.7 ms | 5.3 ms |
| Avatar file | 7.8 MB | 9.8 MB | 20.7 MB |

### Synthetic data

600 frames of likeness's built-in head with random expressions and head poses (yaw ±40°, pitch ±20°,
roll ±10°), 540 for training and 60 held out.

<p align="center">
  <img src="images/held-out.jpg" width="100%" alt="Held-out frames: ground truth next to the avatar" />
</p>
<p align="center"><sub>Held-out frames: ground truth (left of each pair) and the avatar trained on ground-truth data.</sub></p>

With exact cameras and weights the avatar reproduces unseen expressions and poses at 34.3 dB: the binding,
the rasteriser and the training are not the bottleneck. Two additions account for most of that: view-dependent
colour (30.5 → 32.6 dB, because the synthetic head is lit by fixed directional lights and its shading changes
with every head turn) and adaptive densification (32.6 → 34.3 dB, 46k → 89k Gaussians).

### Tracking versus ground truth

The same 600 synthetic images, tracked by likeness as a real video would be, with the true field of view.
These runs predate view-dependent colour.

| Training data | Held-out PSNR | SSIM |
|---|---|---|
| Ground-truth cameras and weights | 30.5 dB | 0.974 |
| Tracked, likeness default settings | 21.0 dB | 0.904 |
| Tracked, faithful settings (`FAITHFUL_DRIVE`) | 21.7 dB | 0.913 |
| Tracked, faithful, per-frame expression refinement | 21.6 dB | 0.913 |

<p align="center">
  <img src="images/tracked-vs-ground-truth.jpg" width="100%" alt="Columns: ground truth, ground-truth trained, tracked, tracked with expression refinement" />
</p>
<p align="center"><sub>Ground truth; avatars trained on ground truth, on tracked data, and on tracked data with per-frame
expression refinement (sharper features and silhouette at the same score).</sub></p>

- **Tracking accuracy sets the ceiling.** Held-out frames are posed with tracked weights, which differ from
  the truth by 0.09 on average; that, not the splats, costs most of the gap.
- **Faithful settings help.** likeness's defaults exaggerate expressions for stylised avatars. Geometrically
  faithful settings halve the jaw error (0.20 → 0.11) and improve every metric.
- **Per-frame expression refinement** leaves the held-out score unchanged (those frames still use tracked
  weights) but gives a visibly sharper avatar.
- **Per-frame camera refinement** didn't help once cameras are PnP-refined, so it's off by default.
- **Assumed field of view.** With likeness's webcam default (65°) instead of the true 28°, scores drop
  further (20.0 dB); research footage is often far narrower than a webcam.

### Real data

Subject `person_0004` of the [INSTA](https://github.com/Zielon/INSTA) dataset: 1500 masked 512×512 frames of
a consenting study participant, tracked by likeness with the sequence's intrinsics (12.3° field of view);
1465 frames tracked, 1319 for training, 146 held out.

| Setting | Gaussians | Held-out PSNR | SSIM | Mouth PSNR | Training |
|---|---|---|---|---|---|
| 1 Gaussian per triangle, 6000 steps | 46k | 25.9 dB | 0.912 | | 103 s |
| + expression correction, no per-frame refinement | 46k | 26.05 dB | 0.914 | | 102 s |
| + 12000 steps | 46k | 26.25 dB | 0.917 | | 203 s |
| 3 Gaussians per triangle, 12000 steps | 137k | 26.6 dB | 0.920 | | 323 s |
| 3 per triangle, 12000 steps, view-dependent colour | 137k | 26.6 dB | 0.919 | | 362 s |
| Densification ablation, 6000 steps: baseline | 46k | 26.06 dB | 0.914 | 28.87 dB | 108 s |
| … + densification | 89k | **26.77 dB** | **0.923** | 29.18 dB | 128 s |
| … + extra mouth loss weight | 46k | 25.99 dB | 0.913 | 28.99 dB | 119 s |
| … + both | 89k | 26.51 dB | 0.921 | 29.18 dB | 141 s |
| Densified, 12000 steps (best) | 172k | **27.04 dB** | **0.926** | **29.26 dB** | 351 s |

Realism ablation (6000 steps, densification on; LPIPS-VGG on the full held-out frame):

| Setting | PSNR | SSIM | LPIPS ↓ | Mouth PSNR | Training |
|---|---|---|---|---|---|
| Pixel losses only | 26.76 dB | 0.923 | 0.129 | 29.10 dB | 149 s |
| + LPIPS-VGG loss (weight 0.1) | 26.55 dB | 0.917 | **0.094** | 28.89 dB | 405 s |
| + expression-dependent colour | 26.81 dB | 0.923 | 0.130 | **29.38 dB** | 142 s |
| + both (default) | 26.60 dB | 0.917 | 0.096 | 29.10 dB | 436 s |
| + both, LPIPS on a 256 px crop | 26.63 dB | 0.917 | 0.120 | 29.20 dB | 239 s |
| + both, mouth refit to 2D landmarks at capture | 26.52 dB | 0.916 | 0.123 | 29.05 dB | 237 s (256 px LPIPS) |
| + Mip-Splatting 3D filter (pixel losses) | 26.61 dB | 0.922 | | 29.00 dB | 137 s |
| Best: 30000 steps, 300k budget, both | **27.16 dB** | 0.922 | **0.083** | 29.28 dB | 44 min |

The perceptual loss trades a little PSNR for markedly more realistic texture (pores, freckles and eyebrow
hairs instead of a smooth surface); downscaling its input to save time gives most of that back. The mouth refit
tightened the landmark fit but not the avatar, and the 3D filter made no difference on this long-lens footage,
so both are off by default.

Densification is the largest single gain: with 89k adaptively placed Gaussians it beats 137k fixed ones in a
third of the time. An extra loss weight around the mouth barely helps the mouth and costs overall quality, so
it's off by default (`--mouth-weight`). Removing view-dependent colour from the mouth interior doesn't show in
these scores but removes the coloured speckles it produced at new angles.

Hair, skin, head pose and mouth shapes reproduce well. Fine skin texture is softer than in the footage, and
the mouth interior (teeth, tongue), rarely visible in the frames, stays grainy under wide-open expressions.
The capture's light is soft, so view-dependent colour adds little here.

Renders are shown for non-commercial research; INSTA's frames and the trained avatar are not redistributed.

## Reproducing

```bash
# synthetic: synthetic.html -> Capture, then
cd trainer && uv run likeness-splat-train ../data/synthetic --out ../runs/synthetic
# real: capture with likeness-capture (see training.md), then
uv run likeness-splat-train ../data/<subject> --out ../runs/<subject>
```

Scores vary by a few tenths of a dB between runs. The real-data results above were measured with the earlier
browser capture (since replaced by likeness-capture), which held out every tenth frame and scored against its
own masks; new captures use a fixed held-out set scored inside the face (see [Training](training.md)).
