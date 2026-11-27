# Training an avatar

Training needs an Apple-silicon Mac (the rasteriser runs on the GPU through Metal) and
[uv](https://docs.astral.sh/uv/). The first run installs the trainer's Python environment, including
PyTorch and [metalsplat](https://github.com/tchauffi/metalsplat) pinned to a reviewed commit. The perceptual
loss uses [LPIPS](https://github.com/richzhang/PerceptualSimilarity), whose VGG-16 backbone (about 530 MB) is
downloaded into the torch cache on first use; `--lpips-weight 0` avoids it.

## 1. Capture a dataset

Run `npm run dev` and open http://localhost:5173/capture.html. Datasets are written to `data/<name>/`
(git-ignored).

### From a video or the webcam

Under **From a video**, choose a video file or press **Record webcam** (90 s).

- 1–2 minutes of a single face, starting with about two seconds of a relaxed, neutral face: likeness
  calibrates on it.
- Turn the head (about ±40° left and right, some up and down), talk, and make expressions.
- Even, diffuse light. The avatar keeps the capture's lighting.

Each frame is tracked, cropped square around the face, masked to hair and skin with MediaPipe's selfie
segmenter, and given a PnP-refined camera. Capture assumes a webcam-like 65° horizontal field of view.

### From an image sequence

For a research dataset's frames, with the background already removed: `captureFromImages()` in
[`src/captureImages.ts`](../src/captureImages.ts) tracks square, face-centred RGBA frames and uses their
alpha as the mask. Pass the sequence's true field of view and principal point: datasets are often cropped from
long-lens footage, where a 65° assumption would be badly wrong.

```ts
import { LikenessTracker } from "likeness";
import { captureFromImages } from "./src/captureImages";
import { FAITHFUL_DRIVE } from "./src/tracking";

const tracker = await LikenessTracker.create({
  worker: false,                 // process() runs on the main thread
  hfov: 12.34,                   // the sequence's horizontal field of view, degrees
  options: { ...FAITHFUL_DRIVE, smoothing: 0.1 },
});
const frames = names.map((name) => ({ name, load: async () => createImageBitmap(await (await fetch(dir + name)).blob()) }));
await captureFromImages(frames, tracker, { dataset: "subject", principal: [cx, cy] });
```

Pass `reference` to use 512×512 source frames in place instead of writing copies.

Check the dataset's licence before training on it or sharing results. Many research datasets allow
non-commercial research only and don't allow redistributing the data or models derived from it.

### Synthetic

Under **Synthetic dataset**, press **Capture**. likeness's built-in head is rendered with random expressions
and head poses, with exact ground-truth cameras and weights. It's the reference for checking the pipeline.

## 2. Train

```bash
cd trainer
uv run likeness-splat-train ../data/me --out ../runs/me
```

About 7 minutes for 6000 steps (about 90k Gaussians after densification; 2 minutes with `--lpips-weight 0`).
For the best quality use `--iters 30000 --max-gaussians 300000` (about 300k Gaussians, 45 minutes). The trainer prints held-out PSNR and SSIM (every tenth frame is held out) and writes:

| File | |
|---|---|
| `avatar.lsplat` | The avatar, for the viewer |
| `test-previews.png` | Held-out frames: ground truth next to the render |
| `metrics.json` | Scores (PSNR, SSIM, LPIPS-VGG, PSNR around the mouth and at 2× zoom), Gaussian count, timings and the loss history |

### Options

| Flag | Default | |
|---|---|---|
| `--iters` | 6000 | Training steps |
| `--per-tri` | 1 | Gaussians per bound triangle |
| `--parts` | the parts likeness renders | ICT mesh parts to bind Gaussians to |
| `--view-dependent` | on | Degree-1 view-dependent colour |
| `--refine-expressions` | auto (on for tracked data) | Per-frame expression weight refinement |
| `--expression-correction` | auto (on for tracked data) | Learnt gain and offset on tracked weights, stored with the avatar |
| `--refine-cameras` | off | Per-frame camera corrections |
| `--densify` | on | Adaptive density control (split, clone, prune), keeping each Gaussian bound to its triangle |
| `--densify-top` | 0.1 | Fraction of visible Gaussians split or cloned per round |
| `--max-gaussians` | 200000 | Densification budget |
| `--lpips-weight` | 0.1 | LPIPS-VGG perceptual loss on the head's box, ramped in after 30% of training (0 disables it) |
| `--lpips-res` | 512 | Longest side of the crop the perceptual loss sees; 256 is about 2× faster but loses most of the perceptual gain |
| `--dynamic-color` | on | Expression-dependent colour (wrinkles, fold shadows, mouth interior) |
| `--mip-filter` | off | Mip-Splatting 3D smoothing filter; helps captures from close, wide cameras more than long-lens ones |
| `--mouth-weight` | 0 | Extra L1 weight around the mouth |
| `--eval-data` | | Score on another dataset's held-out frames |
| `--ict` | `public/likeness/ict` | The ICT model files (copied from likeness by `npm run assets`) |

## 3. Drive it

Open the viewer, press **Avatar…** and pick `runs/me/avatar.lsplat`. To make it the default, copy it to
`public/avatars/default.lsplat` (git-ignored, so an avatar trained on licensed data stays on your machine); the
viewer loads it instead of the synthetic sample. Or open `/?avatar=<url>`. Then choose **Webcam**, **Video
file** or **Demo performer**.

## Dataset format

`data/<name>/frames.json` ([`src/dataset.ts`](../src/dataset.ts)), plus one RGBA PNG per frame:

```jsonc
{
  "version": 1,
  "source": "tracked",            // or "synthetic"
  "width": 512, "height": 512,
  "expressionNames": ["browDown_L", "..."],   // ICT order
  "identity": [0.12, -0.4],       // ICT identity coefficients
  "frames": [{
    "file": "000000.png",
    "R_wc": [1, 0, 0, 0, -1, 0, 0, 0, -1],    // model -> camera rotation, row-major (OpenCV axes)
    "t_wc": [0.0, 0.01, 0.62],                // metres
    "fx": 1026.8, "fy": 1026.8, "cx": 256, "cy": 256,
    "weights": [0, 0.12, "..."],              // ICT expression weights
    "split": "train"                          // or "test"
  }]
}
```
