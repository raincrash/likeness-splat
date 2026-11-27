<h1 align="center">likeness-splat</h1>

<p align="center">
  <strong>Photoreal Gaussian-splat head avatars, trained on a Mac and driven live in the browser.</strong><br/>
  Capture a face from any video, train in minutes on Apple silicon, and puppeteer it in real time with
  <a href="https://github.com/raincrash/likeness">likeness</a> face tracking.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-3b82f6"></a>
  <img alt="three.js" src="https://img.shields.io/badge/three.js-r187-3b82f6">
  <img alt="WebGL2" src="https://img.shields.io/badge/WebGL2-renderer-3b82f6">
  <img alt="PyTorch MPS" src="https://img.shields.io/badge/PyTorch-Apple%20silicon-3b82f6">
</p>

<p align="center">
  <img src="docs/images/splat-expression.jpg" width="100%" alt="A photoreal Gaussian-splat avatar of INSTA subject person_0004, talking, at a three-quarter angle" />
</p>
<p align="center"><sub>Avatar of <a href="https://github.com/Zielon/INSTA">INSTA</a> subject <code>person_0004</code> in the browser viewer, posed with an expression and head angle set by hand.
299k Gaussians, trained in 44 minutes on a MacBook.</sub></p>

likeness-splat builds 3D Gaussian Splatting avatars that move. Every Gaussian is bound to a triangle of the
[ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit) face mesh, following the GaussianAvatars approach on a
permissively licensed model instead of FLAME. likeness tracks expressions and head pose from a webcam, a
video or any stream; the mesh deforms, and the splats follow.

> [!IMPORTANT]
> **End to end on a laptop.** Capture from a video, image sequence or webcam in the browser, train on the
> Mac's GPU, and drive the result live at display rate: 299k Gaussians posed and rendered in about 5 ms per
> frame, with no server and no CUDA.

## Highlights

- **Animatable 3DGS.** Gaussians live in their triangle's local frame, so any expression likeness tracks
  re-poses them.
- **Photoreal appearance.** A perceptual (LPIPS) loss for skin texture, view-dependent colour for shading as
  the head turns, and expression-dependent colour for wrinkles, fold shadows and the mouth interior.
- **Adaptive densification that keeps the binding.** Gaussians split and clone where the error is high, and
  every child stays attached to its parent's triangle.
- **Capture from anything.** Webcam, video files or image sequences, with likeness tracking, segmentation
  masks and perspective (PnP) camera refinement. A synthetic mode renders exact ground truth for testing.
- **Training on Apple silicon.** PyTorch on the GPU through the
  [metalsplat](https://github.com/tchauffi/metalsplat) rasteriser: 2 minutes for a quick avatar, 45 for the
  best one.
- **Real-time web viewer.** Gaussians posed in the vertex shader from per-triangle frames (about 2 ms of CPU
  per tracked frame, whatever the avatar's size), viewed through the lens they were captured with.
- **Verified maths.** The TypeScript viewer and the Python trainer place every Gaussian identically, checked
  by a shared test fixture.

## Results

Subject `person_0004` of the [INSTA](https://github.com/Zielon/INSTA) dataset (Zielonka et al., CVPR 2023):
1500 masked 512×512 frames of a consenting study participant talking and turning their head, filmed with a
long lens (12.3° field of view). No FLAME tracking from the dataset is used: likeness tracks every frame itself
(1465 of 1500 tracked), with PnP-refined cameras. 1319 frames train the avatar; every tenth frame (146) is held
out, so scores are on unseen combinations of expression and head pose. Apple M5 Pro.

| Setting | Gaussians | Training | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|
| Fixed: 1 Gaussian per triangle, pixel losses | 46k | 2 min | 26.1 dB | 0.914 | |
| Densified, pixel losses | 89k | 2 min | 26.8 dB | 0.923 | 0.129 |
| Densified, + perceptual loss and expression-dependent colour | 89k | 7 min | 26.6 dB | 0.917 | 0.096 |
| **Best:** 30,000 steps, 300k budget, all of the above | 299k | 44 min | **27.2 dB** | **0.922** | **0.083** |

<p align="center">
  <img src="docs/images/insta-held-out.jpg" width="100%" alt="Avatar renders of four held-out INSTA frames" />
</p>
<p align="center"><sub>Avatar renders of held-out frames (unseen expression and pose combinations), posed with likeness's tracked weights.</sub></p>

<p align="center">
  <img src="docs/images/insta-expressions.jpg" width="100%" alt="The INSTA avatar in the live viewer, smiling and with raised brows, from both sides" />
</p>
<p align="center"><sub>The same avatar in the browser viewer, posed with expressions and head angles set by hand.</sub></p>

The perceptual loss is what makes skin read as skin: pores, freckles and eyebrow hairs instead of a smooth,
waxy surface (LPIPS 0.129 → 0.096, for a small PSNR cost). The mouth interior, rarely visible in the sequence,
is the weakest part, and the gap to a synthetic upper bound (34.3 dB with exact cameras and weights) is mostly
tracking. Ablations and the synthetic benchmarks: [Results](docs/results.md).

Renders of INSTA subject `person_0004` are shown for non-commercial research. The dataset's frames and the
trained avatar are not redistributed; get the data from [INSTA](https://github.com/Zielon/INSTA) under its
licence and reproduce the avatar with [Training](docs/training.md#from-an-image-sequence).

## Quick start

Requires Node 16+ and a browser with WebGL2. Training additionally requires an Apple-silicon Mac and
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/raincrash/likeness-splat.git
cd likeness-splat
npm install
npm run dev
```

Open http://localhost:5173 and press **Webcam**, **Video file** or **Demo performer** (no camera needed:
likeness's built-in head is animated and tracked like a webcam). The viewer loads your own avatar from
`public/avatars/default.lsplat` if you've trained one (see below), and otherwise the bundled synthetic sample.

## Train your own avatar

1. **Capture.** Open http://localhost:5173/capture.html, choose a 1–2 minute video of one face (or **Record
   webcam**): a neutral face for the first two seconds, then head turns, talking and expressions, in even light.
2. **Train.**
   ```bash
   cd trainer
   uv run likeness-splat-train ../data/me --out ../runs/me                       # quick, ~7 min
   uv run likeness-splat-train ../data/me --out ../runs/me --iters 30000 \
     --max-gaussians 300000                                                       # best, ~45 min
   ```
3. **Drive it.** In the viewer, **Avatar…** → `runs/me/avatar.lsplat`, or copy it to
   `public/avatars/default.lsplat` to load it by default.

Image sequences, synthetic datasets, trainer options and the dataset format: [Training](docs/training.md).

## Use it in your own page

```ts
import * as THREE from "three";
import { IctModel, LikenessTracker, assetUrl } from "likeness";
import { SplatHead } from "./src/splatAvatar";
import { FAITHFUL_DRIVE } from "./src/tracking";

const model = await IctModel.load(assetUrl("ict"));
const head = await SplatHead.load("/avatars/me.lsplat", model);
scene.add(head.object);

const tracker = await LikenessTracker.create({ options: FAITHFUL_DRIVE });
tracker.on("frame", (frame) => head.applyTracker(tracker, frame)); // expressions and head pose
await tracker.start();                                             // webcam, <video> or any MediaStream

renderer.setAnimationLoop(() => {
  head.update();
  renderer.render(scene, camera);
});
```

`SplatHead.setWeights()` and `setHeadRotation()` pose the avatar directly, for animation from other sources.

## Documentation

| | |
|---|---|
| [How it works](docs/how-it-works.md) | Triangle binding, capture, PnP refinement, training, the GPU viewer |
| [Training](docs/training.md) | Capturing datasets, trainer options, the dataset format |
| [Results](docs/results.md) | Benchmarks, ablations, real-data results |
| [File format](docs/file-format.md) | The `.lsplat` avatar file |

## Project layout

```
src/                   browser: viewer, renderer, capture, binding maths, file format
  splatRenderer.ts     WebGL2 splat renderer for three.js
  splatAvatar.ts       SplatHead: load an avatar and pose it
  binding.ts           triangle frames and Gaussian placement
  capture*.ts, pnp.ts  dataset capture and camera refinement
trainer/               Python trainer (PyTorch + metalsplat)
tests/, trainer/tests  cross-language binding and format tests
```

Run the tests with `npm test`, and in `trainer/`: `uv run python tests/test_binding.py` and `uv run python tests/test_densify.py`.

## Limitations

- Lighting is baked in: the avatar keeps the capture's light, with degree-1 view dependence.
- Gaussians stay within about a triangle's size of the mesh, so hair far from the scalp is approximated. The
  rarely seen mouth interior (teeth, tongue) is grainy under wide-open expressions.
- Quality on real video is bounded by tracking accuracy (see [Results](docs/results.md)).
- Training runs on Apple silicon only; the viewer runs in any WebGL2 browser.

## Acknowledgements

likeness-splat builds on [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
(Kerbl et al., 2023), [GaussianAvatars](https://shenhanqian.github.io/gaussian-avatars) (Qian et al., 2024),
[Mip-Splatting](https://niujinshuchong.github.io/mip-splatting/) (Yu et al., 2024), the
[ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit) face model (USC ICT), the
[metalsplat](https://github.com/tchauffi/metalsplat) rasteriser, Google's
[MediaPipe](https://ai.google.dev/edge/mediapipe), and [likeness](https://github.com/raincrash/likeness).
Real-data experiments used the [INSTA](https://github.com/Zielon/INSTA) dataset (Zielonka et al., 2023).

## License

likeness-splat is released under the [MIT License](LICENSE). Third-party components keep their own licences:
the ICT-FaceKit model and likeness (MIT), metalsplat (MIT, used by the trainer) and MediaPipe (Apache-2.0,
fetched at runtime). The sample avatar is trained on renders of the ICT-FaceKit model.
