"""Trains a Gaussian-splat head avatar bound to the ICT-FaceKit mesh.

Every Gaussian lives in the local frame of one mesh triangle (src/binding.ts, binding.py). Per step, the
mesh is posed with a frame's ICT expression weights, the Gaussians follow their triangles, metalsplat
renders them from the frame's camera, and a photometric loss updates their local parameters. Because
Gaussians stay attached to triangles, the avatar can be re-posed by any expression likeness tracks.

    uv run likeness-splat-train ../data/synthetic --out ../runs/synthetic
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from metalsplat.camera import Camera
from metalsplat.filter3d import apply_3d_filter, compute_3d_filter
from likeness_metrics import appearance
from metalsplat.losses import ssim
from metalsplat.ops.project import project_gaussians
from metalsplat.ops.rasterize import rasterize_gaussians
from PIL import Image

from .binding import matrix_to_quat, place, quat_mul, triangle_frames
from .data import Frame, load_dataset
from .densify import densify_and_prune
from .export import write_avatar
from likeness_capture.evaluate import face_regions, face_scores, summarize

from .ict import load_ict

# The ICT parts likeness's built-in head renders (the sclera shells, eyelash cards, tear ducts and eye
# occlusion/blend meshes are hidden there).
DEFAULT_PARTS = ["face", "head_neck", "mouth_socket", "gums_tongue", "teeth",
                 "eye_socket_left", "eye_socket_right", "iris_left", "iris_right"]

# Rank of the expression-dependent colour.
DYN_RANK = 4

# The mouth interior: seen rarely (only with the mouth open), so it gets no view dependence, smaller
# Gaussians, and extra weight in the loss around the mouth.
MOUTH_INTERIOR = ["mouth_socket", "gums_tongue", "teeth"]

# PSNR of an exact copy is capped here so means stay finite (the cap likeness-metrics' protocols use).
MAX_DB = 100.0



class Avatar(torch.nn.Module):
    """Local Gaussian parameters plus which bound triangle each one rides on."""

    def __init__(self, tri: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor, color: torch.Tensor):
        super().__init__()
        n = tri.shape[0]
        self.register_buffer("tri", tri)
        self.mean = torch.nn.Parameter(mean)
        self.log_scale = torch.nn.Parameter(scale.log())
        quat = torch.zeros(n, 4, device=tri.device)
        quat[:, 0] = 1
        self.quat = torch.nn.Parameter(quat)
        self.color_raw = torch.nn.Parameter(torch.logit(color.clamp(0.02, 0.98)))
        self.opacity_raw = torch.nn.Parameter(torch.full((n,), math.log(0.8 / 0.2), device=tri.device))
        # Degree-1 view dependence: colour += A^T d, d = unit direction from the camera to the Gaussian in
        # model space (A: 3 x RGB). The light is fixed relative to the camera, so this also captures shading
        # that changes as the head turns.
        self.sh1 = torch.nn.Parameter(torch.zeros(n, 3, 3, device=tri.device))
        # Expression-dependent colour (low rank): colour += sum_k z_k D_k with z = M w, M a learnt (K x E)
        # map from the expression weights. Wrinkles, fold shadows and the mouth darkening as it opens.
        self.dyn = torch.nn.Parameter(torch.zeros(n, DYN_RANK, 3, device=tri.device))

    # Set by main(): bool per bound triangle, True for the mouth interior.
    interior_tris: torch.Tensor | None = None

    @property
    def interior(self) -> torch.Tensor:
        """Per Gaussian: rides on a mouth-interior triangle."""
        if self.interior_tris is None:
            return torch.zeros_like(self.tri, dtype=torch.bool)
        return self.interior_tris[self.tri]

    def effective_sh1(self) -> torch.Tensor:
        return self.sh1 * (~self.interior).float()[:, None, None]

    def colors(self, view_dirs: torch.Tensor | None, z: torch.Tensor | None = None) -> torch.Tensor:
        c = self.color
        if view_dirs is not None:
            c = c + torch.einsum("nk,nkc->nc", view_dirs, self.effective_sh1())
        if z is not None:
            c = c + torch.einsum("k,nkc->nc", z, self.dyn)
        return c.clamp(0, 1)

    @property
    def scale(self) -> torch.Tensor:
        return self.log_scale.exp()

    @property
    def color(self) -> torch.Tensor:
        return torch.sigmoid(self.color_raw)

    @property
    def opacity(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity_raw)


def init_avatar(verts: torch.Tensor, btris: torch.Tensor, per_tri: int, gen: torch.Generator) -> Avatar:
    """per_tri Gaussians per bound triangle, at random points on it, flat (thin along the normal)."""
    device = verts.device
    t = btris.shape[0]
    tri = torch.arange(t, device=device).repeat_interleave(per_tri)
    centre, R, k = triangle_frames(verts, btris)
    # Random barycentric points (uniform on the triangle), as local coordinates m = R^T (p - T) / k.
    u = torch.rand(tri.shape[0], 2, generator=gen).to(device)
    flip = u.sum(-1) > 1
    u[flip] = 1 - u[flip]
    a, b, c = verts[btris[tri, 0]], verts[btris[tri, 1]], verts[btris[tri, 2]]
    p = a + u[:, :1] * (b - a) + u[:, 1:] * (c - a)
    if per_tri == 1:
        p = centre[tri]
    mean = torch.einsum("nji,nj->ni", R[tri], p - centre[tri]) / k[tri, None]
    scale = torch.tensor([0.6, 0.6, 0.15], device=device).expand(tri.shape[0], 3).clone() / math.sqrt(per_tri)
    color = torch.full((tri.shape[0], 3), 0.6, device=device)
    return Avatar(tri, mean, scale, color)


def rodrigues(w: torch.Tensor) -> torch.Tensor:
    """Rotation matrix of a rotation vector (differentiable, fine at zero)."""
    th2 = (w * w).sum()
    K = torch.zeros(3, 3, device=w.device, dtype=w.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -w[2], w[1], w[2], -w[0], -w[1], w[0]
    th = torch.sqrt(th2 + 1e-12)
    a = torch.where(th2 > 1e-8, torch.sin(th) / th, 1 - th2 / 6)
    b = torch.where(th2 > 1e-8, (1 - torch.cos(th)) / (th2 + 1e-12), 0.5 - th2 / 24)
    return torch.eye(3, device=w.device, dtype=w.dtype) + a * K + b * (K @ K)


class CameraRefinement(torch.nn.Module):
    """Per-frame corrections of tracked cameras: X' = exp([w]) X_cam + dt, learnt with the avatar."""

    def __init__(self, n_frames: int, device: torch.device):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(n_frames, 3, device=device))
        self.t = torch.nn.Parameter(torch.zeros(n_frames, 3, device=device))

    def camera(self, i: int, frame: Frame) -> tuple[torch.Tensor, torch.Tensor]:
        D = rodrigues(self.w[i])
        return D @ frame.R_wc, D @ frame.t_wc + self.t[i]


_EYE = {}


def render(avatar: Avatar, verts: torch.Tensor, btris: torch.Tensor, frame: Frame, width: int, height: int,
           background: torch.Tensor, camera: tuple[torch.Tensor, torch.Tensor] | None = None,
           abs_grad: torch.Tensor | None = None, aux: dict | None = None,
           filter3d: torch.Tensor | None = None, z: torch.Tensor | None = None) -> torch.Tensor:
    """Renders the avatar. `abs_grad` accumulates each Gaussian's absolute screen-space gradient in backward
    (densification); `aux`, if given, receives the projected radii (0 = not visible); `filter3d` is
    Mip-Splatting's per-Gaussian 3D smoothing radius (metres)."""
    centre, R, k = triangle_frames(verts, btris)
    means, quats, scales = place(centre, R, k, avatar.tri, avatar.mean, avatar.quat, avatar.scale)
    opacity = avatar.opacity
    if filter3d is not None:
        scales, opacity = apply_3d_filter(scales, opacity, filter3d)
    # Gaussians go to camera space here (not in metalsplat), so camera corrections get gradients too.
    R_wc, t_wc = camera if camera is not None else (frame.R_wc, frame.t_wc)
    view_dirs = F.normalize(means - (-R_wc.T @ t_wc), dim=-1) if avatar.view_dependent else None
    means = means @ R_wc.T + t_wc
    quats = quat_mul(matrix_to_quat(R_wc)[None].expand_as(quats), quats)
    dev = means.device
    if dev not in _EYE:
        _EYE[dev] = (torch.eye(3, device=dev), torch.zeros(3, device=dev))
    eye, zero = _EYE[dev]
    means2d, depths, conics, radii, valid, comp = project_gaussians(
        means, scales, quats, eye, zero, frame.fx, frame.fy, frame.cx, frame.cy, width, height,
        near=0.05, eps2d=0.3,
    )
    if aux is not None:
        aux["radii"] = radii
    return rasterize_gaussians(means2d, depths, conics, opacity * comp, avatar.colors(view_dirs, z), radii, valid,
                               width, height, background=background, abs_grad_accum=abs_grad)


@torch.no_grad()
def smoothing_filter(avatar: Avatar, base: torch.Tensor, btris: torch.Tensor, frames: list[Frame], width: int,
                     height: int) -> torch.Tensor:
    """Mip-Splatting's 3D filter radius per Gaussian: the finest detail any training camera resolved there
    (Gaussians placed on the neutral mesh; expressions move them only slightly)."""
    centre, R, k = triangle_frames(base, btris)
    means = place(centre, R, k, avatar.tri, avatar.mean, avatar.quat, avatar.scale)[0]
    cams = [Camera(f.R_wc, f.t_wc, f.fx, f.fy, f.cx, f.cy, width, height) for f in frames[:: max(1, len(frames) // 150)]]
    return compute_3d_filter(means, cams, near=0.05)


def mouth_box(verts: torch.Tensor, mouth_verts: torch.Tensor, frame: Frame, R_wc: torch.Tensor, t_wc: torch.Tensor,
              width: int, height: int, pad: float = 0.25) -> tuple[int, int, int, int] | None:
    """Pixel box (x0, y0, x1, y1) around the projected mouth interior, padded; None if off-screen."""
    X = verts[mouth_verts] @ R_wc.T + t_wc
    u = frame.fx * X[:, 0] / X[:, 2] + frame.cx
    v = frame.fy * X[:, 1] / X[:, 2] + frame.cy
    x0, x1, y0, y1 = u.min().item(), u.max().item(), v.min().item(), v.max().item()
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    x0, x1 = max(0, int(x0 - px)), min(width, int(x1 + px) + 1)
    y0, y1 = max(0, int(y0 - py)), min(height, int(y1 + py) + 1)
    return (x0, y0, x1, y1) if x1 - x0 > 4 and y1 - y0 > 4 else None


def target_image(frame: Frame, background: torch.Tensor) -> torch.Tensor:
    img = frame.image.float() / 255
    rgb, a = img[..., :3], img[..., 3:]
    return rgb * a + background * (1 - a)


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Full-image PSNR (dB) of (H, W, 3) images in 0..1, from likeness-metrics."""
    return appearance.psnr(pred, gt, max_db=MAX_DB).item()


def lpips_vgg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """LPIPS-VGG distance of two (H, W, 3) images in 0..1 (likeness-metrics; differentiable in ``a``)."""
    return appearance.lpips(a, b, net="vgg")


def lpips_ready(device: torch.device, required: bool) -> bool:
    """Whether likeness-metrics' LPIPS-VGG weights are fetched (loads them once). Missing weights stop training
    when the perceptual loss needs them; otherwise LPIPS is only a metric and is skipped."""
    from likeness_metrics.judges.lpips import load  # noqa: PLC0415 (loads the weights)

    try:
        load("vgg", device, torch.float32)
    except FileNotFoundError as e:
        if required:
            raise SystemExit(f"{e}\n(the LPIPS-VGG loss needs it: run: likeness-metrics weights fetch vgg16 "
                             "lpips-vgg, or train with --lpips-weight 0)") from None
        print(f"LPIPS skipped: {e}", flush=True)
        return False
    return True


def evaluate(avatar: Avatar, ict, base: torch.Tensor, btris: torch.Tensor, test: list[Frame], width: int, height: int,
             filt: torch.Tensor | None, corrected, dyn_z, mouth_verts: torch.Tensor, with_lpips: bool,
             regions: dict, dump_test: str | None, device: torch.device) -> dict:
    """Scores the avatar on held-out frames (unseen expression + pose combinations), rendered on black.

    Every number is computed by likeness-metrics (appearance.psnr / ssim / lpips)."""
    black = torch.zeros(3, device=device)
    scores, ssims, mouth_scores, zoom_scores, lpips_scores = [], [], [], [], []
    previews, face_rows = [], []
    with torch.no_grad():
        for i, frame in enumerate(test):
            w_eval = corrected(frame.weights).clamp(-0.2, 1.2)
            verts = ict.evaluate(base, w_eval)
            pred = render(avatar, verts, btris, frame, width, height, black, filter3d=filt,
                          z=dyn_z(w_eval)).clamp(0, 1)
            gt = target_image(frame, black)
            if dump_test:
                Path(dump_test).mkdir(parents=True, exist_ok=True)
                Image.fromarray((pred.cpu().numpy() * 255).round().astype(np.uint8)).save(Path(dump_test) / frame.file)
            scores.append(psnr(pred, gt))
            if frame.file in regions:
                # Scored on the source pixels inside the face region; LPIPS on the face's box (likeness-capture).
                face, source_index = regions[frame.file]
                gt_rgb = frame.image[..., :3].float() / 255
                face_rows.append({"file": frame.file, "source_index": source_index,
                                  **face_scores(pred, gt_rgb, face, lpips="vgg" if with_lpips else None)})
            ssims.append(appearance.ssim(pred, gt).item())
            if with_lpips:
                lpips_scores.append(lpips_vgg(pred, gt).item())
            box = mouth_box(verts, mouth_verts, frame, frame.R_wc, frame.t_wc, width, height)
            if box:
                x0, y0, x1, y1 = box
                mouth_scores.append(psnr(pred[y0:y1, x0:x1], gt[y0:y1, x0:x1]))
            if i < 40:
                # Shown larger than captured: render at 2x and compare with the upscaled frame. Detail finer
                # than the training cameras resolved shows up here as speckle (Mip-Splatting's zoom-in test).
                z = Frame(frame.R_wc, frame.t_wc, frame.fx * 2, frame.fy * 2, frame.cx * 2, frame.cy * 2,
                          frame.weights, frame.image, frame.split, frame.file, frame.source_index)
                pred2 = render(avatar, verts, btris, z, width * 2, height * 2, black, filter3d=filt,
                               z=dyn_z(w_eval)).clamp(0, 1)
                gt2 = F.interpolate(gt.permute(2, 0, 1)[None], scale_factor=2, mode="bicubic", align_corners=False)
                zoom_scores.append(psnr(pred2, gt2[0].permute(1, 2, 0).clamp(0, 1)))
            if i < 6:
                previews.append(torch.cat([gt, pred], dim=1))
    return {"psnr": scores, "ssim": ssims, "mouth": mouth_scores, "zoom": zoom_scores, "lpips": lpips_scores,
            "previews": previews, "face_rows": face_rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="dataset folder (frames.json + images)")
    ap.add_argument("--out", required=True, help="output folder (avatar.lsplat, previews, metrics)")
    ap.add_argument("--ict", help="folder with ict.json + ict.bin (default: the files bundled with likeness-capture)")
    ap.add_argument("--iters", type=int, help="training steps (default 30000, or 6000 with --quick)")
    ap.add_argument("--per-tri", type=int, default=1, help="Gaussians per bound triangle")
    ap.add_argument("--view-dependent", choices=["on", "off"], default="on",
                    help="degree-1 view-dependent colour (pose-dependent shading)")
    ap.add_argument("--densify", choices=["on", "off"], default="on",
                    help="adaptive density control: split/clone where the error is high, prune transparent Gaussians")
    ap.add_argument("--max-gaussians", type=int,
                    help="densification budget (default 300000, or 200000 with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help="preview recipe: 6000 steps, 200k Gaussians (about 7 min); the defaults favour quality "
                         "(30000 steps, 300k Gaussians, about 40–60 min). Explicit --iters / --max-gaussians win")
    ap.add_argument("--densify-top", type=float, default=0.1,
                    help="fraction of visible Gaussians (highest screen-space gradient) split or cloned per round")
    ap.add_argument("--mip-filter", choices=["on", "off"], default="off",
                    help="Mip-Splatting 3D smoothing filter: no detail finer than the training cameras resolved, "
                         "so the avatar stays clean when shown larger than it was captured")
    ap.add_argument("--lpips-weight", type=float, default=0.1,
                    help="weight of the LPIPS-VGG perceptual loss, ramped in after 30%% of training (0 to disable)")
    ap.add_argument("--lpips-res", type=int, default=512,
                    help="longest side of the crop the perceptual loss sees (smaller is faster but loses most of the gain)")
    ap.add_argument("--dynamic-color", choices=["on", "off"], default="on",
                    help="expression-dependent colour (wrinkles, fold shadows, mouth interior)")
    ap.add_argument("--mouth-weight", type=float, default=0.0,
                    help="extra L1 weight on the region around the mouth (0 to disable)")
    ap.add_argument("--parts", default=",".join(DEFAULT_PARTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--eval-data", help="evaluate on this dataset's test frames instead (e.g. ground truth for a tracked copy)")
    ap.add_argument("--dump-test", help="write each held-out frame's render (RGB on black, PNG named like the frame) here")
    ap.add_argument("--refine-cameras", choices=["auto", "on", "off"], default="off",
                    help="learn per-frame camera corrections (default off; auto: on for tracked datasets)")
    ap.add_argument("--refine-expressions", choices=["auto", "on", "off"], default="auto",
                    help="learn per-frame corrections of the tracked expression weights, so the avatar fits the "
                         "images rather than tracking noise (auto: on for tracked datasets)")
    ap.add_argument("--expression-correction", choices=["auto", "on", "off"], default="auto",
                    help="learn a per-expression gain and offset on tracked weights, kept in the avatar and applied "
                         "when driving it (auto: on for tracked datasets)")
    args = ap.parse_args()
    preset_iters, preset_max = (6000, 200_000) if args.quick else (30000, 300_000)
    if args.iters is None:
        args.iters = preset_iters
    if args.max_gaussians is None:
        args.max_gaussians = preset_max

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type != "mps":
        raise SystemExit("metalsplat needs an Apple GPU (PyTorch MPS).")
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ict = load_ict(args.ict, device)
    data = load_dataset(args.data, ict.expression_names, device)
    train, test = data.split("train"), data.split("test")
    if args.eval_data:
        eval_data = load_dataset(args.eval_data, ict.expression_names, device)
        if (eval_data.width, eval_data.height) != (data.width, data.height):
            raise SystemExit(f"--eval-data is {eval_data.width}x{eval_data.height}, but the training data is "
                             f"{data.width}x{data.height}; the two must match")
        test = eval_data.split("test")
        seen = {f.source_index for f in train if f.source_index is not None}
        leaked = sorted({f.source_index for f in test if f.source_index in seen})
        if leaked:
            print(f"warning: {len(leaked)} --eval-data test frames share a source_index with training frames "
                  f"(e.g. {leaked[:5]}); they are not held out", flush=True)
    parts = [p for p in args.parts.split(",") if p]
    btris = ict.tris[ict.part_triangles(parts).to(device)]
    base = ict.base(data.identity)
    avatar = init_avatar(base, btris, args.per_tri, gen)
    avatar.view_dependent = args.view_dependent == "on"
    # Bound-triangle ranges per part (part_triangles concatenates them in order).
    interior_tris = torch.zeros(btris.shape[0], dtype=torch.bool, device=device)
    offset = 0
    for part in parts:
        a, b = ict.parts[part]["tris"]
        if part in MOUTH_INTERIOR:
            interior_tris[offset:offset + (b - a)] = True
        offset += b - a
    avatar.interior_tris = interior_tris
    mouth_verts = torch.cat([torch.arange(*ict.parts[p]["verts"]) for p in MOUTH_INTERIOR if p in ict.parts]).to(device)
    n = avatar.tri.shape[0]
    print(f"{len(train)} train / {len(test)} test frames at {data.width}x{data.height}, "
          f"{btris.shape[0]} triangles, {n} Gaussians; loaded in {time.time() - t0:.1f} s", flush=True)

    refine = args.refine_cameras == "on" or (args.refine_cameras == "auto" and data.source == "tracked")
    cams = CameraRefinement(len(train), device) if refine else None
    if refine:
        print("refining per-frame cameras", flush=True)
    refine_w = args.refine_expressions == "on" or (args.refine_expressions == "auto" and data.source == "tracked")
    dw = torch.nn.Parameter(torch.zeros(len(train), len(ict.expression_names), device=device)) if refine_w else None
    if refine_w:
        print("refining per-frame expression weights", flush=True)
    # Tracking under- or over-reports some shapes consistently (e.g. jaw opening): a global per-expression
    # gain and offset, w' = w (1 + g) + b, captures that part of the error. Unlike per-frame refinement it
    # also applies to new frames, so it ships with the avatar.
    correct = args.expression_correction == "on" or (args.expression_correction == "auto" and data.source == "tracked")
    n_e = len(ict.expression_names)
    corr_g = torch.nn.Parameter(torch.zeros(n_e, device=device)) if correct else None
    corr_b = torch.nn.Parameter(torch.zeros(n_e, device=device)) if correct else None
    if correct:
        print("learning a global expression correction", flush=True)

    def corrected(w: torch.Tensor) -> torch.Tensor:
        return w * (1 + corr_g) + corr_b if corr_g is not None else w

    dynamic = args.dynamic_color == "on"
    dyn_map = torch.nn.Parameter(torch.zeros(DYN_RANK, n_e, device=device)) if dynamic else None
    if dynamic:
        torch.nn.init.normal_(dyn_map, std=0.3)  # z starts informative; the per-Gaussian directions start at zero

    def dyn_z(w: torch.Tensor) -> torch.Tensor | None:
        return dyn_map @ w if dyn_map is not None else None

    # LPIPS-VGG (likeness-metrics): the perceptual loss (if weighted) and an evaluation metric.
    with_lpips = lpips_ready(device, required=args.lpips_weight > 0)
    lpips_loss = with_lpips and args.lpips_weight > 0

    opt = torch.optim.Adam([
        *([{"params": [cams.w], "lr": 2e-4}, {"params": [cams.t], "lr": 5e-5}] if cams else []),
        *([{"params": [dyn_map], "lr": 1e-3}, {"params": [avatar.dyn], "lr": 2.5e-3}] if dynamic else []),
        *([{"params": [corr_g, corr_b], "lr": 1e-3}] if correct else []),
        *([{"params": [dw], "lr": 2e-3}] if dw is not None else []),
        {"params": [avatar.mean], "lr": 2e-3, "name": "mean"},
        {"params": [avatar.log_scale], "lr": 5e-3},
        {"params": [avatar.quat], "lr": 1e-3},
        {"params": [avatar.color_raw], "lr": 1e-2},
        *([{"params": [avatar.sh1], "lr": 2.5e-3}] if avatar.view_dependent else []),
        {"params": [avatar.opacity_raw], "lr": 2e-2},
    ], eps=1e-15)
    mean_lr0 = 2e-3

    densify_on = args.densify == "on"
    densify_every, densify_from, densify_until = 500, 500, int(args.iters * 0.6)
    grad_accum = torch.zeros(n, device=device)
    vis_count = torch.zeros(n, device=device)

    mip = args.mip_filter == "on"
    filt = smoothing_filter(avatar, base, btris, train, data.width, data.height) if mip else None

    history = []
    t_train = time.time()
    for it in range(1, args.iters + 1):
        # Position learning rate decays to 1% (as in 3DGS).
        for g in opt.param_groups:
            if g.get("name") == "mean":
                g["lr"] = mean_lr0 * 0.01 ** (it / args.iters)
        fi = int(torch.randint(len(train), (1,), generator=gen))
        frame = train[fi]
        bg = torch.rand(3, generator=gen).to(device)  # random background: the alpha must be right too
        weights = frame.weights
        if it > 300:
            weights = corrected(weights)
            if dw is not None:
                weights = weights + dw[fi]
            weights = weights.clamp(-0.2, 1.2)
        verts = ict.evaluate(base, weights)
        # Camera corrections start after a warm-up, once the avatar roughly fits.
        cam = cams.camera(fi, frame) if cams is not None and it > 300 else None
        aux: dict = {}
        pred = render(avatar, verts, btris, frame, data.width, data.height, bg, cam,
                      abs_grad=grad_accum if densify_on else None, aux=aux, filter3d=filt, z=dyn_z(weights))
        gt = target_image(frame, bg)
        l1 = (pred - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(pred, gt))
        if lpips_loss and it > 0.3 * args.iters:
            # Perceptual loss on the head's box (LPIPS-VGG), ramped in over 10% of training.
            ramp = min(1.0, (it - 0.3 * args.iters) / (0.1 * args.iters))
            ys, xs = torch.nonzero(frame.image[..., 3] > 0, as_tuple=True)
            if ys.numel():
                y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                a = pred[y0:y1, x0:x1].permute(2, 0, 1)[None]
                b = gt[y0:y1, x0:x1].permute(2, 0, 1)[None]
                side = max(y1 - y0, x1 - x0)
                if side > args.lpips_res:  # VGG on a smaller crop: most of the gain at a fraction of the cost
                    s_ = args.lpips_res / side
                    a = F.interpolate(a, scale_factor=s_, mode="bilinear", align_corners=False, antialias=True)
                    b = F.interpolate(b, scale_factor=s_, mode="bilinear", align_corners=False, antialias=True)
                loss = loss + ramp * args.lpips_weight * lpips_vgg(a[0].permute(1, 2, 0), b[0].permute(1, 2, 0))
        if dynamic:
            loss = loss + 1e-4 * avatar.dyn.square().sum(dim=(1, 2)).mean()
        if args.mouth_weight > 0:
            R_c, t_c = cam if cam is not None else (frame.R_wc, frame.t_wc)
            box = mouth_box(verts.detach(), mouth_verts, frame, R_c.detach(), t_c.detach(), data.width, data.height)
            if box:
                x0, y0, x1, y1 = box
                loss = loss + args.mouth_weight * (pred[y0:y1, x0:x1] - gt[y0:y1, x0:x1]).abs().mean()
        # Keep Gaussians on their triangles: penalise drifting more than one triangle size away, or
        # growing past 0.6 of it (the GaussianAvatars regularisers; 0.3 for the mouth interior), so they
        # deform with the mesh.
        max_scale = torch.where(avatar.interior, 0.3, 0.6)[:, None]
        loss = loss + 0.01 * F.relu(avatar.mean.norm(dim=-1) - 1.0).mean() + F.relu(avatar.scale - max_scale).mean()
        if dw is not None:
            loss = loss + 1e-3 * dw[fi].square().sum()  # stay near the tracked weights
        if corr_g is not None:
            loss = loss + 1e-4 * (corr_g.square().sum() + corr_b.square().sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if densify_on:
            vis_count += (aux["radii"] > 0).float()
            if densify_from <= it <= densify_until and it % densify_every == 0:
                avg = grad_accum / vis_count.clamp_min(1)
                st = densify_and_prune(avatar, opt, avg, vis_count >= 0.2 * densify_every, top_fraction=args.densify_top,
                                       max_gaussians=args.max_gaussians, generator=gen)
                grad_accum = torch.zeros(avatar.tri.shape[0], device=device)
                vis_count = torch.zeros(avatar.tri.shape[0], device=device)
                if mip:
                    filt = smoothing_filter(avatar, base, btris, train, data.width, data.height)
                print(f"densify @ {it}: {st.before} -> {st.after} (split {st.split}, cloned {st.cloned}, pruned {st.pruned})",
                      flush=True)
        if mip and it % 1000 == 0:
            filt = smoothing_filter(avatar, base, btris, train, data.width, data.height)
        if it % args.log_every == 0 or it == args.iters:
            with torch.no_grad():
                p = psnr(pred.clamp(0, 1), gt)
            el = time.time() - t_train
            history.append({"iter": it, "loss": loss.item(), "psnr": p, "seconds": el})
            print(f"iter {it:6d}  loss {loss.item():.4f}  psnr {p:5.2f} dB  {el / it * 1000:.0f} ms/iter", flush=True)

    # Held-out frames from likeness-capture come with a face region (eval/), scored on the source pixels.
    regions = face_regions(Path(args.eval_data or args.data))
    ev = evaluate(avatar, ict, base, btris, test, data.width, data.height, filt, corrected, dyn_z, mouth_verts,
                  with_lpips, regions, args.dump_test, device)
    scores, ssims, mouth_scores, zoom_scores, lpips_scores = (
        ev["psnr"], ev["ssim"], ev["mouth"], ev["zoom"], ev["lpips"])
    previews, face_rows = ev["previews"], ev["face_rows"]
    metrics = {
        "train_seconds": time.time() - t_train,
        "iters": args.iters,
        "gaussians": n,
        "test_frames": len(test),
        "test_psnr": float(np.mean(scores)) if scores else None,
        "test_ssim": float(np.mean(ssims)) if ssims else None,
        "test_mouth_psnr": float(np.mean(mouth_scores)) if mouth_scores else None,
        "test_lpips_vgg": float(np.mean(lpips_scores)) if lpips_scores else None,
        "test_zoom2x_psnr": float(np.mean(zoom_scores)) if zoom_scores else None,
        "gaussians_final": int(avatar.tri.shape[0]),
        **({"face": summarize(face_rows, len(train))} if face_rows else {}),
        "history": history,
    }
    if scores:
        print(f"test: PSNR {metrics['test_psnr']:.2f} dB, SSIM {metrics['test_ssim']:.4f}, "
              f"LPIPS {metrics['test_lpips_vgg'] if metrics['test_lpips_vgg'] is not None else float('nan'):.4f}, mouth PSNR "
              f"{metrics['test_mouth_psnr'] or float('nan'):.2f} dB, 2x zoom PSNR {metrics['test_zoom2x_psnr'] or float('nan'):.2f} dB "
              f"over {len(test)} held-out frames; "
              f"{metrics['gaussians_final']} Gaussians, trained in {metrics['train_seconds']:.0f} s", flush=True)
    else:
        print(f"no held-out frames: skipped evaluation; "
              f"{metrics['gaussians_final']} Gaussians, trained in {metrics['train_seconds']:.0f} s", flush=True)
    if face_rows:
        lp = metrics["face"].get("face_lpips")
        print(f"held-out face: PSNR {metrics['face']['face_psnr']:.2f} dB, SSIM {metrics['face']['face_ssim']:.4f}, "
              f"LPIPS {lp if lp is not None else float('nan'):.4f} "
              f"over {len(face_rows)} frames (compare runs with likeness-splat-compare)", flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if previews:
        grid = torch.cat(previews, dim=0).cpu().numpy()
        Image.fromarray((grid * 255).round().astype(np.uint8)).save(out / "test-previews.png")

    with torch.no_grad():
        quat = F.normalize(avatar.quat, dim=-1)
        size = write_avatar(
            out / "avatar.lsplat",
            triangle_count=btris.shape[0],
            tri=avatar.tri.cpu().numpy(),
            mean=avatar.mean.cpu().numpy(),
            quat=quat.cpu().numpy(),
            scale=avatar.scale.cpu().numpy(),
            color=avatar.color.cpu().numpy(),
            opacity=avatar.opacity.cpu().numpy(),
            sh1=avatar.effective_sh1().cpu().numpy() if avatar.view_dependent else None,
            filter3d=filt.cpu().numpy() if filt is not None else None,
            dyn=avatar.dyn.cpu().numpy() if dynamic else None,
            identity=data.identity.cpu().tolist(),
            expression_names=ict.expression_names,
            parts=parts,
            extra={
                # The training lens and distance: the viewer frames the avatar the way it was captured.
                "camera": {
                    "fovY": math.degrees(2 * math.atan(data.height / 2 / float(np.median([f.fy for f in train])))),
                    "distance": float(np.median([(-f.R_wc.T @ f.t_wc).norm().item() for f in train])),
                },
                **({"dynamicColor": {"map": dyn_map.cpu().tolist()}} if dynamic else {}),
                "trainedOn": Path(args.data).name,
                "testPsnr": metrics["test_psnr"],
                **({"expressionCorrection": {"gain": (1 + corr_g).cpu().tolist(), "bias": corr_b.cpu().tolist()}}
                   if corr_g is not None else {}),
            },
        )
    print(f"wrote {out / 'avatar.lsplat'} ({size / 1e6:.2f} MB)")
    if corr_g is not None:
        top = sorted(zip(ict.expression_names, corr_g.tolist(), corr_b.tolist()), key=lambda r: -abs(r[1]) - abs(r[2]))[:6]
        print("largest expression corrections (gain, offset): " + ", ".join(f"{n} x{1 + g:.2f} {b:+.2f}" for n, g, b in top))


if __name__ == "__main__":
    main()
