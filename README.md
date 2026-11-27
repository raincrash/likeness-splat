<h1 align="center">likeness-splat</h1>

<p align="center">
  <strong>Gaussian-splat head avatars, trained on a Mac and driven live in the browser by face tracking.</strong><br/>
  Built on <a href="https://github.com/raincrash/likeness">likeness</a>: any webcam or video in, a photoreal splat head out.
</p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-3b82f6">
  <img alt="three.js" src="https://img.shields.io/badge/three.js-r187-3b82f6">
  <img alt="PyTorch MPS" src="https://img.shields.io/badge/PyTorch-MPS-3b82f6">
</p>

<p align="center">
  <img src="docs/images/splat-expression.jpg" width="100%" alt="A Gaussian-splat head rendered in the browser with an open-mouth smile and raised brows" />
</p>
<p align="center"><sub>Gaussians bound to the ICT-FaceKit mesh, rendered in the browser viewer with an expression it never saw in training.</sub></p>

> [!IMPORTANT]
> **A live 3D Gaussian Splatting avatar on top of likeness's tracking.** Each Gaussian rides on a triangle
> of the ICT-FaceKit face mesh (the GaussianAvatars idea, on an MIT-licensed model instead of FLAME). likeness
> tracks expression weights and head pose from any video source; the mesh deforms; the splats follow. Training
> runs on an Apple-silicon GPU in 1.5 to 6 minutes; the browser poses and renders 137k Gaussians in about 3.4 ms.

## How it works

1. **Capture.** `capture.html` writes a dataset: 512×512 RGBA frames (alpha = the head's mask), each with a
   pinhole camera and the 57 ICT expression weights that posed it.
   - *Synthetic:* likeness's built-in head, rendered with random expressions and head poses and exact ground
     truth. Validates the whole pipeline without a camera.
   - *From a video or the webcam:* likeness tracks every frame (expressions, head pose, the face's identity
     shape), MediaPipe's selfie segmenter masks hair and skin, and each camera is refined with a perspective
     PnP fit against MediaPipe's 2D landmarks (likeness's own pose estimate puts the face 10–25% too close,
     since MediaPipe's depths are only relative).
2. **Train** (`trainer/`, PyTorch on the Apple GPU through [metalsplat](https://github.com/tchauffi/metalsplat)).
   One Gaussian per mesh triangle, parameterised in the triangle's local frame (`mean = T + k R m`,
   `rotation = R q`, `scale = k s`). Per step: pose the mesh with a frame's weights, place the Gaussians,
   rasterise from the frame's camera over a random background colour (so the silhouette is learnt too), and
   minimise L1 + D-SSIM, with GaussianAvatars' position and scale regularisers keeping each Gaussian on its
   triangle. Colours are view-dependent (degree 1, in model space): the light is fixed relative to the
   camera, so this also learns shading that changes as the head turns. For tracked data the per-frame
   expression weights are refined jointly, so the avatar learns the face rather than the tracking noise, and a
   per-expression gain and offset on tracked weights is learnt and stored with the avatar, so driving it
   applies the same mapping.
3. **View** (`index.html`). likeness tracks a source in Web Workers; on each tracked frame the CPU poses the
   mesh and rebuilds the triangle frames (about 1.5 ms, whatever the number of Gaussians) and uploads them;
   the vertex shader places every Gaussian in its triangle, projects it with the same EWA maths the trainer
   used, and the quads are blended back to front after a 16-bit counting sort whose depths also come from
   the triangle frames.

The binding maths exists twice, in `src/binding.ts` and `trainer/likeness_splat/binding.py`; a shared fixture
checks they place every Gaussian identically (means within 1e-8 m, covariances within 1e-7 relative).

## Results

Apple M5 Pro. 600 frames at 512×512, 540 for training and 60 held out (unseen expression and pose
combinations), 6000 steps.

| Training data | Held-out PSNR | SSIM | Training time |
|---|---|---|---|
| Synthetic, ground-truth cameras and weights | **32.6 dB** | **0.982** | 88 s (15 ms/step) |
| Same images, tracked by likeness (default settings, true field of view) | 21.0 dB | 0.904 | 83 s |
| Tracked with faithful settings (`FAITHFUL_DRIVE`) | 21.7 dB | 0.914 | 82 s |
| Tracked, faithful, per-frame expression refinement | 21.6 dB | 0.913 | 100 s |

The tracked rows predate view-dependent colour (which took the ground-truth row from 30.5 to 32.6 dB: the
synthetic head is lit by fixed directional lights, so its shading changes with every head turn).

<p align="center">
  <img src="docs/images/held-out.jpg" width="100%" alt="Held-out frames: ground truth next to the avatar trained on ground truth" />
</p>
<p align="center"><sub>Held-out frames, ground truth (left of each pair) and the avatar trained on ground-truth data.</sub></p>

<p align="center">
  <img src="docs/images/tracked-vs-ground-truth.jpg" width="100%" alt="Columns: ground truth, ground-truth-trained, tracked, tracked with expression refinement" />
</p>
<p align="center"><sub>Ground truth, then avatars trained on ground truth, on tracked data, and on tracked data with per-frame
expression refinement (sharper features and silhouette, at the same score).</sub></p>

What the numbers say:

- **The renderer and binding are not the bottleneck.** With exact cameras and weights the avatar reproduces
  unseen expressions and poses at 32.6 dB.
- **Tracking accuracy is.** Held-out frames are posed with tracked weights, which differ from the truth by 0.09
  on average; that, not the splats, costs most of the 9 dB. likeness's default settings exaggerate expressions
  for stylised avatars; driving and training with geometrically faithful settings halves the jaw error
  (0.20 → 0.11) and improves every metric.
- **Per-frame expression refinement** doesn't move the held-out score (those frames still use tracked weights)
  but gives a visibly sharper avatar. Per-frame camera refinement did not help after PnP, so it's off by default.
- The synthetic performer is the same ICT model the tracker fits, without hair or skin texture, so real faces
  will look different, in both directions: richer texture to learn, harder tracking.

**Real data.** On subject `person_0004` of the [INSTA](https://github.com/Zielon/INSTA) dataset (1500 masked
512×512 frames of a consenting study participant), tracked by likeness with the sequence's true intrinsics:
1465 frames tracked, 1319 for training. With `--per-tri 3 --iters 12000` (137k Gaussians, 6 minutes):
**26.6 dB PSNR, SSIM 0.919 on 146 held-out frames** (one Gaussian per triangle and 6000 steps: 25.9 dB, 0.912,
in under 2 minutes). Hair, skin, head pose and mouth shapes reproduce well; fine skin texture is softer than in
the footage and the mouth interior is noisy. INSTA's licence is non-commercial research only and doesn't
allow passing on derived work, so no renders or avatar of that subject are included here.

Viewer cost at 1890×1292 with 137k Gaussians: 1.5 ms of CPU per tracked frame (mesh and triangle frames), and
3.4 ms for a full update (pose, re-sort, render).

## Quick start

Needs Node 16+, and for training an Apple-silicon Mac with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/raincrash/likeness-splat.git
cd likeness-splat
npm install
npm run dev
```

Open http://localhost:5173 and press **Demo performer** (no camera needed: likeness's built-in head is
animated, rendered to a stream and tracked like a webcam), **Webcam**, or **Video file**. A sample avatar,
trained on the synthetic dataset, loads by default; **Avatar…** opens another `.lsplat` file.

## Train your own

1. **Record.** Open http://localhost:5173/capture.html. Under *From a video*, choose a 1–2 minute video of
   one face, or **Record webcam**. Start with about two seconds of a relaxed, neutral face (calibration),
   then turn the head (about ±40°), talk and make expressions, in even light. The dataset lands in
   `data/<name>/`.
2. **Train.**
   ```bash
   cd trainer
   uv run likeness-splat-train ../data/me --out ../runs/me
   ```
   About 90 seconds for 6000 steps (add `--per-tri 3 --iters 12000` for the best quality, about 6 minutes). It prints held-out PSNR and SSIM, and writes `runs/me/avatar.lsplat`,
   `test-previews.png` (ground truth | render) and `metrics.json`.
3. **Drive it.** Load `runs/me/avatar.lsplat` with **Avatar…**, or copy it to `public/avatars/` and open
   `/?avatar=./avatars/me.lsplat`.

**From an image sequence** (frames of a research dataset, background already removed): `captureFromImages()`
in `src/captureImages.ts` tracks square, face-centred RGBA frames, using their alpha as the mask. Pass the
sequence's true field of view to the tracker; narrow, long-lens crops are common in such datasets, and
likeness otherwise assumes a 65° webcam.

```ts
import { LikenessTracker } from "likeness";
import { captureFromImages } from "./src/captureImages";
import { FAITHFUL_DRIVE } from "./src/tracking";

const tracker = await LikenessTracker.create({ worker: false, hfov: 12.34, options: { ...FAITHFUL_DRIVE, smoothing: 0.1 } });
const frames = names.map((name) => ({ name, load: async () => createImageBitmap(await (await fetch(dir + name)).blob()) }));
await captureFromImages(frames, tracker, { dataset: "subject", principal: [cx, cy] });
```

For the synthetic pipeline instead: *Synthetic dataset* → **Capture** in capture.html, then
`uv run likeness-splat-train ../data/synthetic --out ../runs/synthetic`.

Useful trainer flags: `--iters`, `--per-tri` (Gaussians per triangle; `--per-tri 3 --iters 12000` is the
best-quality setting, about 5 minutes), `--parts` (ICT parts to bind to), `--view-dependent on|off`,
`--refine-expressions on|off|auto`, `--expression-correction on|off|auto`, `--refine-cameras on|off|auto`,
`--eval-data` (score on another dataset's held-out frames).

## Use it in your own page

```ts
import { IctModel, LikenessTracker, assetUrl } from "likeness";
import { SplatHead } from "./src/splatAvatar";
import { FAITHFUL_DRIVE } from "./src/tracking";

const model = await IctModel.load(assetUrl("ict"));
const head = await SplatHead.load("/avatars/me.lsplat", model);
scene.add(head.object);                                   // a three.js scene

const tracker = await LikenessTracker.create({ options: FAITHFUL_DRIVE });
tracker.on("frame", (f) => head.applyTracker(tracker, f)); // weights + head pose
await tracker.start();                                     // webcam, <video> or any MediaStream
renderer.setAnimationLoop(() => { head.update(); renderer.render(scene, camera); });
```

## Files

| Path | What |
|---|---|
| `src/binding.ts` | Triangle frames and Gaussian placement (matches `trainer/likeness_splat/binding.py`) |
| `src/splatRenderer.ts` | WebGL2 splat renderer for three.js: Gaussians posed in the vertex shader from triangle frames, EWA projection, Mip-Splatting compensation, view-dependent colour, counting sort |
| `src/splatAvatar.ts` | `SplatHead`: load an avatar, pose it from weights or a tracker |
| `src/format.ts`, `trainer/likeness_splat/export.py` | The `.lsplat` file: a JSON header and typed arrays (2.6 MB for 46k Gaussians, 7.8 MB for 137k) |
| `src/capture.ts`, `src/captureVideo.ts`, `src/captureImages.ts`, `src/pnp.ts` | Dataset capture: synthetic, tracked from video or an image sequence, with PnP camera refinement |
| `src/viewer.ts` | The live viewer |
| `trainer/likeness_splat/` | `ict.py` (the face model in PyTorch), `data.py`, `train.py` |
| `tests/`, `trainer/tests/` | Cross-language binding and format tests (`npm test`, `uv run python tests/test_binding.py`) |

## Limitations

- View dependence is degree 1 only; lighting is baked in, so the avatar keeps the capture's light.
- No adaptive densification: a fixed number of Gaussians per triangle. Hair far beyond the scalp, and
  anything far from the mesh, is only approximated. The mouth interior (teeth, tongue) is seen rarely and
  stays noisy.
- Real-video quality depends on likeness's tracking; held-out scores on tracked data are well below the
  ground-truth case above. The capture assumes a 65° horizontal field of view.
- Training needs an Apple-silicon GPU (metalsplat); the viewer runs in any WebGL2 browser.

## License

MIT. Third-party parts keep their licences: the ICT-FaceKit face model (MIT, USC ICT) and likeness (MIT),
[metalsplat](https://github.com/tchauffi/metalsplat) (MIT, used by the trainer), and MediaPipe (Apache-2.0,
fetched at runtime). The sample avatar is trained on renders of the ICT-FaceKit model.
