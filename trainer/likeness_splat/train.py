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
from metalsplat.losses import psnr, ssim
from metalsplat.ops.project import project_gaussians
from metalsplat.ops.rasterize import rasterize_gaussians
from PIL import Image

from .binding import matrix_to_quat, place, quat_mul, triangle_frames
from .data import Frame, load_dataset
from .export import write_avatar
from .ict import load_ict

# The ICT parts likeness's built-in head renders (the sclera shells, eyelash cards, tear ducts and eye
# occlusion/blend meshes are hidden there).
DEFAULT_PARTS = ["face", "head_neck", "mouth_socket", "gums_tongue", "teeth",
                 "eye_socket_left", "eye_socket_right", "iris_left", "iris_right"]

REPO = Path(__file__).resolve().parents[2]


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

    def colors(self, view_dirs: torch.Tensor | None) -> torch.Tensor:
        c = self.color
        if view_dirs is None:
            return c
        return (c + torch.einsum("nk,nkc->nc", view_dirs, self.sh1)).clamp(0, 1)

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
           background: torch.Tensor, camera: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    centre, R, k = triangle_frames(verts, btris)
    means, quats, scales = place(centre, R, k, avatar.tri, avatar.mean, avatar.quat, avatar.scale)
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
    return rasterize_gaussians(means2d, depths, conics, avatar.opacity * comp, avatar.colors(view_dirs), radii, valid,
                               width, height, background=background)


def target_image(frame: Frame, background: torch.Tensor) -> torch.Tensor:
    img = frame.image.float() / 255
    rgb, a = img[..., :3], img[..., 3:]
    return rgb * a + background * (1 - a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="dataset folder (frames.json + images)")
    ap.add_argument("--out", required=True, help="output folder (avatar.lsplat, previews, metrics)")
    ap.add_argument("--ict", default=str(REPO / "public/likeness/ict"), help="folder with ict.json + ict.bin")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--per-tri", type=int, default=1, help="Gaussians per bound triangle")
    ap.add_argument("--view-dependent", choices=["on", "off"], default="on",
                    help="degree-1 view-dependent colour (pose-dependent shading)")
    ap.add_argument("--parts", default=",".join(DEFAULT_PARTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--eval-data", help="evaluate on this dataset's test frames instead (e.g. ground truth for a tracked copy)")
    ap.add_argument("--refine-cameras", choices=["auto", "on", "off"], default="off",
                    help="learn per-frame camera corrections (auto: on for tracked datasets)")
    ap.add_argument("--refine-expressions", choices=["auto", "on", "off"], default="auto",
                    help="learn per-frame corrections of the tracked expression weights, so the avatar fits the "
                         "images rather than tracking noise (auto: on for tracked datasets)")
    ap.add_argument("--expression-correction", choices=["auto", "on", "off"], default="auto",
                    help="learn a per-expression gain and offset on tracked weights, kept in the avatar and applied "
                         "when driving it (auto: on for tracked datasets)")
    args = ap.parse_args()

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
        test = load_dataset(args.eval_data, ict.expression_names, device).split("test")
    parts = [p for p in args.parts.split(",") if p]
    btris = ict.tris[ict.part_triangles(parts).to(device)]
    base = ict.base(data.identity)
    avatar = init_avatar(base, btris, args.per_tri, gen)
    avatar.view_dependent = args.view_dependent == "on"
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

    opt = torch.optim.Adam([
        *([{"params": [cams.w], "lr": 2e-4}, {"params": [cams.t], "lr": 5e-5}] if cams else []),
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
        pred = render(avatar, verts, btris, frame, data.width, data.height, bg, cam)
        gt = target_image(frame, bg)
        l1 = (pred - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(pred, gt))
        # Keep Gaussians on their triangles: penalise drifting more than one triangle size away, or
        # growing past 0.6 of it (the GaussianAvatars regularisers), so they deform with the mesh.
        loss = loss + 0.01 * F.relu(avatar.mean.norm(dim=-1) - 1.0).mean() + F.relu(avatar.scale - 0.6).mean()
        if dw is not None:
            loss = loss + 1e-3 * dw[fi].square().sum()  # stay near the tracked weights
        if corr_g is not None:
            loss = loss + 1e-4 * (corr_g.square().sum() + corr_b.square().sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % args.log_every == 0 or it == args.iters:
            with torch.no_grad():
                p = psnr(pred.clamp(0, 1), gt).item()
            el = time.time() - t_train
            history.append({"iter": it, "loss": loss.item(), "psnr": p, "seconds": el})
            print(f"iter {it:6d}  loss {loss.item():.4f}  psnr {p:5.2f} dB  {el / it * 1000:.0f} ms/iter", flush=True)

    # Evaluation on held-out frames (unseen expression + pose combinations), on black.
    black = torch.zeros(3, device=device)
    scores, ssims = [], []
    previews = []
    with torch.no_grad():
        for i, frame in enumerate(test):
            verts = ict.evaluate(base, corrected(frame.weights).clamp(-0.2, 1.2))
            pred = render(avatar, verts, btris, frame, data.width, data.height, black).clamp(0, 1)
            gt = target_image(frame, black)
            scores.append(psnr(pred, gt).item())
            ssims.append(ssim(pred, gt).item())
            if i < 6:
                previews.append(torch.cat([gt, pred], dim=1))
    metrics = {
        "train_seconds": time.time() - t_train,
        "iters": args.iters,
        "gaussians": n,
        "test_frames": len(test),
        "test_psnr": float(np.mean(scores)) if scores else None,
        "test_ssim": float(np.mean(ssims)) if ssims else None,
        "history": history,
    }
    print(f"test: PSNR {metrics['test_psnr']:.2f} dB, SSIM {metrics['test_ssim']:.4f} over {len(test)} held-out frames; "
          f"trained in {metrics['train_seconds']:.0f} s", flush=True)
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
            sh1=avatar.sh1.cpu().numpy() if avatar.view_dependent else None,
            identity=data.identity.cpu().tolist(),
            expression_names=ict.expression_names,
            parts=parts,
            extra={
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
