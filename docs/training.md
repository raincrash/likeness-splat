# Training an avatar

Training needs an Apple-silicon Mac (the rasteriser runs on the GPU through Metal) and
[uv](https://docs.astral.sh/uv/). The first run installs the trainer's Python environment, including
PyTorch, [metalsplat](https://github.com/tchauffi/metalsplat) and
[likeness-metrics](https://github.com/raincrash/likeness-metrics), each pinned to a reviewed commit. Every score
the trainer reports comes from likeness-metrics, and its LPIPS-VGG is also the perceptual loss. Its weights
(VGG-16, about 530 MB, and the LPIPS layers) are fetched once, after accepting their licences:

```bash
uv run likeness-metrics weights fetch vgg16 lpips-vgg
```

If VGG-16 is already in your torch cache, add `--from ~/.cache/torch/hub/checkpoints/vgg16-397923af.pth`
to copy it instead. Without them the trainer stops unless run with `--lpips-weight 0`, which then skips the LPIPS score.

## 1. Capture a dataset

Real footage goes through [likeness-capture](https://github.com/raincrash/likeness-capture), cloned next to this
repo (the trainer imports it). It writes the dataset this trainer reads:

```bash
cd ../likeness-capture
uv run likeness-capture run ~/Movies/me.mp4 --out ../likeness-splat/data/me          # a video
uv run likeness-capture run frames/ --out ../likeness-splat/data/subject --hfov 12.34   # an image sequence
```

- 1–2 minutes of a single face, starting with about two seconds of a relaxed, neutral face: the tracker
  calibrates on it.
- Turn the head (about ±40° left and right, some up and down), talk, and make expressions.
- Even, diffuse light. The avatar keeps the capture's lighting.
- The face doesn't need to fill the frame: upper-body footage is cropped to the head. Pass `--hfov` when you
  know the field of view (long lenses can't be estimated from the face).

Each frame gets a SAM 2.1 mask, a ViTMatte alpha for the hair, a face-fit camera and ICT expression weights,
and is cropped square around the face. likeness-capture's README has the details.

Check the dataset's licence before training on it or sharing results. Many research datasets allow
non-commercial research only and don't allow redistributing the data or models derived from it.

### Synthetic

Run `npm run dev`, open http://localhost:5173/synthetic.html and press **Capture**. likeness's built-in head is
rendered with random expressions and head poses, with exact ground-truth cameras and weights, into
`data/<name>/` (git-ignored). It's the reference for checking the trainer: any gap between it and a real
capture is down to the capture.

Working on likeness-capture at the same time? Point the trainer at your checkout with
`uv pip install -e ../../likeness-capture` in `trainer/` (until the next `uv sync`).

## 2. Train

```bash
cd trainer
uv run likeness-splat-train ../data/me --out ../runs/me
```

The defaults are the best-quality recipe: 30000 steps and up to 300k Gaussians, about 40–60 minutes depending on the number of frames. `--quick`
trains a preview in about 7 minutes (6000 steps, 200k budget, about 90k used). The trainer prints held-out PSNR and SSIM
and writes:

| File | |
|---|---|
| `avatar.lsplat` | The avatar, for the viewer |
| `test-previews.png` | Held-out frames: ground truth next to the render |
| `metrics.json` | Scores (PSNR, SSIM, LPIPS-VGG, PSNR around the mouth and at 2× zoom), the held-out face scores (`face`), Gaussian count, timings and the loss history |

### Held-out scores

likeness-capture holds out a fixed set of source frames (30 by default, spread over the clip, with 0.2 s
on either side that training can't use) and writes a face region for each (`eval/`). The trainer renders those
frames and scores them inside the face, against the source pixels. The region comes from the face landmarks,
not from the capture's masks, so captures of the same video made with different settings are scored on the
same frames and the same region. `metrics.json` stores 95% bootstrap intervals with each face mean. Compare
runs with:

```bash
uv run likeness-splat-compare ../runs/a ../runs/b
```

The last column is each run's face PSNR minus the first run's, on the same frames, with a paired-bootstrap
interval and p-value.

The plain `PSNR`/`SSIM` line is scored against each capture's own alpha, so it is only comparable between runs
on the same dataset.

### Options

| Flag | Default | |
|---|---|---|
| `--iters` | 30000 | Training steps |
| `--quick` | | Preview recipe: 6000 steps, 200k budget (about 90k used) |
| `--per-tri` | 1 | Gaussians per bound triangle |
| `--parts` | the parts likeness renders | ICT mesh parts to bind Gaussians to |
| `--view-dependent` | on | Degree-1 view-dependent colour |
| `--refine-expressions` | auto (on for tracked data) | Per-frame expression weight refinement |
| `--expression-correction` | auto (on for tracked data) | Learnt gain and offset on tracked weights, stored with the avatar |
| `--refine-cameras` | off | Per-frame camera corrections |
| `--densify` | on | Adaptive density control (split, clone, prune), keeping each Gaussian bound to its triangle |
| `--densify-top` | 0.1 | Fraction of visible Gaussians split or cloned per round |
| `--max-gaussians` | 300000 | Densification budget |
| `--lpips-weight` | 0.1 | LPIPS-VGG perceptual loss on the head's box, ramped in after 30% of training (0 disables it) |
| `--lpips-res` | 512 | Longest side of the crop the perceptual loss sees; 256 is about 2× faster but loses most of the perceptual gain |
| `--dynamic-color` | on | Expression-dependent colour (wrinkles, fold shadows, mouth interior) |
| `--mip-filter` | off | Mip-Splatting 3D smoothing filter; helps captures from close, wide cameras more than long-lens ones |
| `--mouth-weight` | 0 | Extra L1 weight around the mouth |
| `--eval-data` | | Score on another dataset's held-out frames |
| `--ict` | likeness-capture's bundled files | The ICT model files |
| `--dump-test` | | Write each held-out frame's render here |

## 3. Drive it

Open the viewer, press **Avatar…** and pick `runs/me/avatar.lsplat`. To make it the default, copy it to
`public/avatars/default.lsplat` (git-ignored, so an avatar trained on licensed data stays on your machine); the
viewer loads it instead of the synthetic sample. Or open `/?avatar=<url>`. Then choose **Webcam**, **Video
file** or **Demo performer**.

## Dataset format

`data/<name>/frames.json` ([`src/dataset.ts`](../src/dataset.ts)), plus one RGBA PNG per frame. likeness-capture
also writes `source_index` per frame and `eval/` (held-out face regions); the trainer uses them when present.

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
