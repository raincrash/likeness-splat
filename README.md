<h1 align="center">likeness-splat</h1>

<p align="center">
  <strong>Photoreal Gaussian-splat head avatars, trained on a Mac and driven live in the browser.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-3b82f6"></a>
  <img alt="three.js" src="https://img.shields.io/badge/three.js-r187-3b82f6">
  <img alt="WebGL2" src="https://img.shields.io/badge/WebGL2-renderer-3b82f6">
  <img alt="PyTorch MPS" src="https://img.shields.io/badge/PyTorch-Apple%20silicon-3b82f6">
</p>

<p align="center">
  <img src="docs/images/insta-held-out.jpg" width="100%" alt="Four held-out INSTA frames (top) and the avatar's renders of them (bottom)" />
</p>
<p align="center"><sub>INSTA <code>person_0004</code>, frames never seen in training (top) and the avatar rendered with the tracked expression and pose (bottom).</sub></p>

3D Gaussians bound to the triangles of the [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit) face mesh
(GaussianAvatars-style, on a permissively licensed model instead of FLAME). The mesh is posed by
[likeness](https://github.com/raincrash/likeness) face tracking, and the splats follow.

- **Train on Apple silicon** with the [metalsplat](https://github.com/tchauffi/metalsplat) rasteriser:
  densification that keeps every Gaussian bound, perceptual loss, view- and expression-dependent colour.
- **Drive it live** in any WebGL2 browser: about 2 ms of CPU per tracked frame for a 300k-Gaussian avatar.
- **Datasets from any video** with [likeness-capture](https://github.com/raincrash/likeness-capture), including
  upper-body footage, with a fixed held-out set for evaluation.
- **Measured on held-out frames** with [likeness-metrics](https://github.com/raincrash/likeness-metrics): PSNR,
  SSIM and LPIPS over the frame and inside the face, face scores with confidence intervals, and paired tests
  between runs.

## Make an avatar

Needs an Apple-silicon Mac, [uv](https://docs.astral.sh/uv/), ffmpeg and Node 18+.

```bash
git clone https://github.com/raincrash/likeness-capture
git clone https://github.com/raincrash/likeness-splat
cd likeness-capture && uv sync --all-extras
uv run likeness-capture fetch sam2.1-hiera-large vitmatte-base depth-anything-v2-small mediapipe-face-landmarker
```

```bash
# 1. Capture: 1–2 min of one face (neutral for 2 s, then head turns, talking, expressions)
uv run likeness-capture run ~/Movies/me.mp4 --out ../likeness-splat/data/me

# 2. Train (about 40–60 min; --quick for a 7 min preview)
cd ../likeness-splat/trainer
uv run likeness-splat-train ../data/me --out ../runs/me

# 3. Drive it with your webcam
cd .. && npm install && npm run dev     # http://localhost:5173 → Avatar… → runs/me/avatar.lsplat
```

`likeness-splat-compare ../runs/a ../runs/b` compares runs on their held-out frames. Options and the dataset
format: [Training](docs/training.md).

## Viewer only

```bash
git clone https://github.com/raincrash/likeness-splat && cd likeness-splat
npm install && npm run dev
```

Opens with a sample avatar; press **Webcam**, **Video file** or **Demo performer** (no camera needed).

## Use it in your own page

```ts
import { IctModel, LikenessTracker, assetUrl } from "likeness";
import { SplatHead } from "./src/splatAvatar";
import { FAITHFUL_DRIVE } from "./src/tracking";

const head = await SplatHead.load("/avatars/me.lsplat", await IctModel.load(assetUrl("ict")));
scene.add(head.object);

const tracker = await LikenessTracker.create({ options: FAITHFUL_DRIVE });
tracker.on("frame", (frame) => head.applyTracker(tracker, frame));
await tracker.start();                                   // webcam, <video> or any MediaStream

renderer.setAnimationLoop(() => { head.update(); renderer.render(scene, camera); });
```

`setWeights()` and `setHeadRotation()` pose the avatar from other sources.

## Results

Held-out frames (INSTA 60k steps, upper-body 30k), Apple M5 Pro:

| Dataset | Held out | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Face PSNR ↑ | Face LPIPS ↓ |
|---|---|---|---|---|---|---|
| INSTA `person_0004` | last 350 frames (paper protocol) | 24.60 | 0.895 | 0.113 | 31.00 | 0.086 |
| Upper-body video (in the wild) | 30 frames across the clip | 31.46 | 0.946 | 0.040 | 27.67 | 0.076 |

Scored with [likeness-metrics](https://github.com/raincrash/likeness-metrics).

<p align="center">
  <img src="docs/images/upper-body-held-out.jpg" width="100%" alt="Four held-out frames of an upper-body video (top) and the avatar's renders (bottom)" />
</p>
<p align="center"><sub>In the wild: an avatar from a 90 s upper-body video, held-out frames (top) and renders (bottom).</sub></p>

The gap is mostly tracking (gaze and mouth shapes): with exact cameras and expressions the trainer reached
34.3 dB on synthetic data (6k-step recipe). Ablations: [Results](docs/results.md).

## Documentation

| | |
|---|---|
| [Training](docs/training.md) | Trainer options, held-out scores, synthetic reference set, dataset format |
| [How it works](docs/how-it-works.md) | Triangle binding, training, the GPU viewer |
| [Results](docs/results.md) | Benchmarks and ablations |
| [File format](docs/file-format.md) | The `.lsplat` avatar file |

## Limitations

- Lighting is baked in from the capture.
- Hair far from the scalp is approximated; the mouth interior is grainy when wide open.
- Training needs Apple silicon; the viewer runs in any WebGL2 browser.

## Acknowledgements

[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/),
[GaussianAvatars](https://shenhanqian.github.io/gaussian-avatars),
[Mip-Splatting](https://niujinshuchong.github.io/mip-splatting/),
[ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit), [metalsplat](https://github.com/tchauffi/metalsplat),
[MediaPipe](https://ai.google.dev/edge/mediapipe) and the [INSTA](https://github.com/Zielon/INSTA) dataset.

## License

MIT. ICT-FaceKit and likeness are MIT, metalsplat MIT, MediaPipe Apache-2.0. The sample avatar is trained on
renders of the ICT-FaceKit model. INSTA renders are shown for non-commercial research; the dataset and avatars
trained on it are not redistributed.
