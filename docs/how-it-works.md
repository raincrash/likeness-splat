# How it works

likeness-splat is a GaussianAvatars-style head avatar: 3D Gaussians bound to the triangles of a parametric
face mesh, so they move with the mesh as it is posed. The mesh is [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit)
(MIT) rather than FLAME, which keeps the whole stack permissively licensed, and the mesh is driven by
[likeness](https://github.com/raincrash/likeness), which tracks ICT expression weights and head pose from any
video source.

```mermaid
flowchart LR
  subgraph capture["Capture (likeness-capture, Python)"]
    src["video, webcam recording,<br/>image sequence"] --> trk["likeness tracking (ported)<br/>weights, pose, identity"]
    trk --> pnp["PnP camera<br/>refinement"]
    src --> mask["mask + alpha<br/>(SAM 2.1, ViTMatte)"]
  end
  pnp & mask --> ds[("dataset<br/>frames + cameras + weights")]
  subgraph train["Train (Apple GPU)"]
    ds --> fit["pose mesh, place Gaussians,<br/>rasterise (metalsplat), L1 + D-SSIM + LPIPS"]
  end
  fit --> file[(".lsplat avatar")]
  subgraph view["View (browser)"]
    live["likeness tracking<br/>(Web Workers)"] --> pose["mesh + triangle frames<br/>(CPU, ~2 ms)"]
    file --> gpu
    pose --> gpu["place, project, sort, blend<br/>(WebGL2)"]
  end
```

## Binding Gaussians to triangles

For a triangle with vertices A, B, C:

| | |
|---|---|
| centre | T = (A + B + C) / 3 |
| frame | e0 = normalize(B − A), n = normalize((B − A) × (C − A)), e1 = n × e0, R = [e0 e1 n] |
| size | k = √(‖(B − A) × (C − A)‖ / 2), the square root of its area |

A Gaussian stores a local mean m, rotation q and scale s, and is placed with

```
mean = T + k R m        rotation = R q        scale = k s
```

so its world covariance is k² R (q S² qᵀ) Rᵀ. Two regularisers from GaussianAvatars keep each Gaussian on
its triangle, so it deforms with the face instead of floating: ‖m‖ beyond one triangle size, and scales above
0.6 of it, are penalised.

The maths is implemented twice, in [`src/binding.ts`](../src/binding.ts) for the viewer and
[`trainer/likeness_splat/binding.py`](../trainer/likeness_splat/binding.py) for training. A shared fixture
written by the Python tests checks that the viewer places every Gaussian where the trainer did: means within
1e-8 m and covariances within 1e-7, relative.

## Capture

A dataset is a folder of 512×512 RGBA frames (alpha is the head's mask) and a `frames.json` with each frame's
pinhole camera (OpenCV convention) and its 57 ICT expression weights. Real footage is captured with
[likeness-capture](https://github.com/raincrash/likeness-capture), which runs likeness's tracker and the fits
below (ported to Python and checked against this TypeScript to about 1e-6); `synthetic.html` makes the
ground-truth reference set. See [Training](training.md).

**Tracked capture.** likeness tracks each frame for expression weights, head pose and the face's identity
shape. Two things matter for training:

- **Faithful expression settings.** likeness's defaults exaggerate expressions (gain 1.2, mouth ×2, lip motion
  ×1.8) so stylised avatars read well. A photoreal avatar needs weights that match the face geometrically, so
  capture and viewer share `FAITHFUL_DRIVE` ([`src/tracking.ts`](../src/tracking.ts)): gains of 1 and
  likeness's full-face landmark refinement. On ground truth this halves the jaw error (0.20 → 0.11).
- **PnP camera refinement.** likeness's head pose comes from a similarity fit that also uses MediaPipe's
  landmark depths, which are only relative; the face's distance comes out 10–25% too close. Each tracked camera
  is refined with a Levenberg–Marquardt perspective fit of likeness's landmark model, posed with the frame's
  weights, against MediaPipe's 2D landmarks ([`reference/pnp.ts`](../reference/pnp.ts)). On ground truth this halves the
  mesh misalignment (22 → 12 px at 512 px) and brings depth within about 3%.

- **Optional mouth refit** ([`reference/expressionFit.ts`](../reference/expressionFit.ts)). The mouth and jaw weights can be
  refit to MediaPipe's 2D lip and chin landmarks through the PnP camera (projected Gauss–Newton with a prior
  towards the tracked values). It tightens the landmark fit (3.8 → 3.5 px on INSTA, 4.5 → 4.1 mm on ground
  truth) but didn't improve the trained avatar, so it's off by default; capture and viewer must use the same
  setting.

The viewer drives the avatar with likeness's weights directly. The PnP and expression fits are kept in
`reference/` as the reference implementation that likeness-capture's Python port is parity-tested against.

The focal length comes from the capture: likeness-capture estimates it from the face over the clip (and warns
when the footage can't pin it down, as with long lenses), or takes the field of view you pass.

## Training

[`trainer/likeness_splat/train.py`](../trainer/likeness_splat/train.py), PyTorch on the Apple GPU through
[metalsplat](https://github.com/tchauffi/metalsplat), a differentiable Gaussian rasteriser written in Metal.

Each step picks a frame, poses the ICT mesh with its weights (dense expression basis on the GPU), computes the
triangle frames, places the Gaussians, transforms them into the camera, and rasterises them over a random
background colour, so the silhouette (alpha) is learnt too. The loss is 0.8 L1 + 0.2 D-SSIM plus the binding
regularisers. Gaussians are transformed into camera space in PyTorch rather than inside the rasteriser, so
per-frame camera corrections can receive gradients.

- **View-dependent colour.** Each Gaussian adds a degree-1 term in the direction from the camera, expressed in
  model space. The capture light is fixed relative to the camera, so this learns shading that changes as the
  head turns: +2.1 dB on the synthetic set, which is lit by directional lights.
- **Per-frame expression refinement** (tracked data). Each training frame's weights get a small learnt
  offset, regularised towards the tracked value, so the avatar fits the face rather than the tracking noise.
  It sharpens the avatar visibly; it can't help new frames.
- **Expression correction** (tracked data). A per-expression gain and offset on tracked weights, w′ = w·g + b,
  captures what tracking gets consistently wrong. It's stored with the avatar and applied when driving it.
- **Per-frame camera refinement** is available (`--refine-cameras`) but off by default: after PnP it didn't
  help.
- **Adaptive densification** ([`densify.py`](../trainer/likeness_splat/densify.py)). Every 500 steps until 60%
  of training, the top 10% of visible Gaussians by average absolute screen-space gradient (AbsGS) are split
  (if larger than 0.35 of their triangle) or cloned, and transparent ones are pruned. Children are sampled
  from the parent's Gaussian in its triangle's local frame, so they stay bound to that triangle, as in
  GaussianAvatars. Adam moments carry over for surviving Gaussians.
- **Perceptual loss.** After 30% of training an LPIPS-VGG term (weight 0.1, ramped in) is added on the head's
  bounding box. Pixel losses alone average away fine texture the avatar can't place exactly; LPIPS rewards
  texture that looks right, which is most of what reads as photoreal.
- **Expression-dependent colour.** Appearance changes with expression: wrinkles, the shadows of the
  nasolabial folds, the mouth interior darkening as it opens. Each Gaussian has four colour directions D_k,
  mixed by z = M w, a learnt 4 × 57 map from the expression weights; colour = base + view term + Σ z_k D_k.
  It's linear, so the viewer evaluates z once per frame and the shader adds four texture reads.
- **Mip-Splatting 3D filter** (`--mip-filter`, off by default). Each Gaussian gets a minimum size: the finest detail any
  training camera resolved at its position (√0.2 × depth / focal length), added to its covariance with the
  matching opacity compensation. Without it, detail finer than a training pixel turns into speckle when the
  avatar is shown larger than it was captured. The radius is recomputed every 1000 steps and after each
  densification round, and stored with the avatar. On INSTA's long-lens footage (about 0.65 mm per pixel at
  the face) the radius is a fraction of a millimetre and the filter made no measurable difference, so it's
  off by default; it matters more for close, wide captures.
- **Mouth interior.** Teeth, gums and tongue are only visible with the mouth open, so they're the least
  constrained part. ICT's jaw expressions already move the lower teeth and gums with the jaw; on top of that,
  interior Gaussians get no view-dependent colour (which otherwise extrapolates to coloured speckles at new
  angles), a tighter scale limit (0.3 of a triangle instead of 0.6), and the region around the mouth gets an
  extra L1 term (`--mouth-weight`). Evaluation reports PSNR in that region separately.

Training resolution is 512×512 at about 15 ms per step for 46k Gaussians.

## Viewer

[`src/splatRenderer.ts`](../src/splatRenderer.ts) draws one instanced quad per Gaussian in three.js
(WebGL2).

- **Posing on the GPU.** Static Gaussian data (triangle index, local mean and covariance, colour, view-dependent
  term) lives in float textures. Each tracked frame, the CPU evaluates the mesh and the bound triangles' frames
  (about 2 ms, whatever the number of Gaussians) and uploads them; the vertex shader places each Gaussian.
- **Projection** matches the trainer: pinhole EWA splatting with a 0.3 px² low-pass and Mip-Splatting's
  opacity compensation, colours written as sRGB.
- **Framing.** The avatar file records the training lens (vertical field of view) and camera distance, and the
  viewer starts from the same lens. Viewing a long-lens capture through a close, wide camera exaggerates the
  nose and flattens the ears, which reads as a different person; the training lens keeps the proportions.
- **Sorting.** A back-to-front 16-bit counting sort, re-run when the mesh or the view changes. Depths come from
  per-triangle coefficients (depth = d₀ + a·m), so Gaussians are never placed on the CPU.

At 1890×1292 a full update (pose, sort, render) takes about 3.4 ms with 137k Gaussians and 5.7 ms with 172k.
