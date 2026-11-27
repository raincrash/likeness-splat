# Results

Measured on an Apple M5 Pro (48 GB). Every tenth frame of a dataset is held out; held-out frames are
unseen combinations of expression and head pose. PSNR and SSIM are computed on the full 512×512 frame
over black.

## Summary

| Avatar | Gaussians | Training | Held-out PSNR | SSIM |
|---|---|---|---|---|
| Synthetic, ground-truth cameras and weights | 89k | 6000 steps, 125 s | **34.3 dB** | **0.985** |
| Real: INSTA `person_0004`, tracked by likeness | 172k | 12000 steps, 6 min | **27.0 dB** | **0.926** |
| Real: same, default 6000 steps | 89k | 128 s | 26.8 dB | 0.923 |

| Viewer, 1890×1292 | 137k Gaussians | 172k Gaussians |
|---|---|---|
| CPU per tracked frame (mesh and triangle frames) | 1.5 ms | 2.2 ms |
| Full update: pose, re-sort, render | 3.4 ms | 5.7 ms |
| Avatar file | 7.8 MB | 9.8 MB (5.1 MB for 89k) |

## Synthetic data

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

## Tracking versus ground truth

The same 600 synthetic images, tracked by likeness as a real video would be, with the true field of view.
These runs predate view-dependent colour.

| Training data | Held-out PSNR | SSIM |
|---|---|---|
| Ground-truth cameras and weights | 30.5 dB | 0.974 |
| Tracked, likeness default settings | 21.0 dB | 0.904 |
| Tracked, faithful settings (`FAITHFUL_DRIVE`) | 21.7 dB | 0.914 |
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

## Real data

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

Densification is the largest single gain: with 89k adaptively placed Gaussians it beats 137k fixed ones in a
third of the time. An extra loss weight around the mouth barely helps the mouth and costs overall quality, so
it's off by default (`--mouth-weight`). Removing view-dependent colour from the mouth interior doesn't show in
these scores but removes the coloured speckles it produced at new angles.

<p align="center">
  <img src="images/insta-held-out.jpg" width="100%" alt="Avatar renders of four held-out INSTA frames" />
</p>
<p align="center"><sub>Avatar renders of held-out frames, posed with tracked weights (best setting).</sub></p>

Hair, skin, head pose and mouth shapes reproduce well. Fine skin texture is softer than in the footage, and
the mouth interior (teeth, tongue), rarely visible in the frames, stays grainy under wide-open expressions.
The capture's light is soft, so view-dependent colour adds little here.

Renders are shown for non-commercial research; INSTA's frames and the trained avatar are not redistributed.

## Reproducing

```bash
# synthetic: capture.html -> Synthetic dataset -> Capture, then
cd trainer && uv run likeness-splat-train ../data/synthetic --out ../runs/synthetic
# real: capture with captureFromImages() (see training.md), then
uv run likeness-splat-train ../data/<subject> --out ../runs/<subject> --iters 12000
```

Scores vary by a few tenths of a dB between runs.
