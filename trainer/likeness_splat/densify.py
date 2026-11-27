"""Adaptive density control for Gaussians bound to mesh triangles.

The 3DGS recipe (split large Gaussians and clone small ones where the screen-space gradient is high, prune
transparent ones), done in each Gaussian's triangle-local frame so children stay bound to their parent's
triangle and keep deforming with the face, as in GaussianAvatars. Candidates are the top fraction by average
absolute screen-space gradient (AbsGS), so no threshold needs tuning to the image size.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class DensifyStats:
    before: int
    split: int
    cloned: int
    pruned: int
    after: int


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


# Parameters that are per-Gaussian rows (first dimension N), and the buffer that binds them.
PARAMS = ["mean", "log_scale", "quat", "color_raw", "opacity_raw", "sh1", "dyn"]


@torch.no_grad()
def densify_and_prune(
    avatar: torch.nn.Module,
    opt: torch.optim.Optimizer,
    avg_grad: torch.Tensor,
    visible: torch.Tensor,
    *,
    top_fraction: float = 0.05,
    split_scale: float = 0.35,
    min_opacity: float = 0.005,
    max_gaussians: int = 250_000,
    generator: torch.Generator | None = None,
) -> DensifyStats:
    """Splits, clones and prunes `avatar`'s Gaussians in place, migrating `opt`'s Adam state.

    `avg_grad`: (N,) average absolute screen-space gradient since the last round; `visible`: (N,) bool,
    Gaussians seen often enough for it to mean something. A candidate whose largest local scale (in
    triangle units) exceeds `split_scale` is split into two children sampled from it, with scales / 1.6;
    any other candidate is cloned. Growth stops at `max_gaussians`.
    """
    n = avatar.tri.shape[0]
    device = avatar.tri.device
    budget = max(0, max_gaussians - n)
    cand = torch.zeros(n, dtype=torch.bool, device=device)
    if budget and visible.any():
        k = min(budget, max(1, int(visible.sum().item() * top_fraction)))
        scores = torch.where(visible, avg_grad, torch.full_like(avg_grad, -1.0))
        top = torch.topk(scores, k).indices
        cand[top[scores[top] > 0]] = True

    scale = avatar.log_scale.exp()
    large = scale.max(dim=-1).values > split_scale
    split_idx = (cand & large).nonzero(as_tuple=True)[0]
    clone_idx = (cand & ~large).nonzero(as_tuple=True)[0]

    params = [p for p in PARAMS if hasattr(avatar, p)]
    rows: dict[str, list[torch.Tensor]] = {p: [getattr(avatar, p).data] for p in params}
    tri_rows = [avatar.tri]
    sources = [torch.arange(n, device=device)]

    if clone_idx.numel():
        for p in params:
            rows[p].append(getattr(avatar, p).data[clone_idx])
        tri_rows.append(avatar.tri[clone_idx])
        sources.append(torch.full((clone_idx.numel(),), -1, device=device, dtype=torch.long))

    if split_idx.numel():
        # Two children per parent, offset by samples of the parent's own (local) Gaussian.
        rot = quat_to_matrix(avatar.quat.data[split_idx])
        s = scale[split_idx]
        for _ in range(2):
            eps = torch.randn(split_idx.numel(), 3, device="cpu", generator=generator).to(device)
            child = {p: getattr(avatar, p).data[split_idx].clone() for p in params}
            child["mean"] = child["mean"] + torch.einsum("nij,nj->ni", rot, eps * s)
            child["log_scale"] = (s / 1.6).log()
            for p in params:
                rows[p].append(child[p])
            tri_rows.append(avatar.tri[split_idx])
            sources.append(torch.full((split_idx.numel(),), -1, device=device, dtype=torch.long))

    cat = {p: torch.cat(rows[p]) for p in params}
    tri = torch.cat(tri_rows)
    source = torch.cat(sources)

    # Drop split parents (replaced by their children) and transparent Gaussians.
    keep = torch.ones(tri.shape[0], dtype=torch.bool, device=device)
    keep[split_idx] = False
    keep &= torch.sigmoid(cat["opacity_raw"]) > min_opacity
    pruned = int((~keep).sum().item()) - split_idx.numel()

    _replace(avatar, opt, {p: v[keep] for p, v in cat.items()}, source[keep])
    avatar.tri = tri[keep]
    return DensifyStats(n, split_idx.numel(), clone_idx.numel(), pruned, int(keep.sum().item()))


def _replace(avatar: torch.nn.Module, opt: torch.optim.Optimizer, values: dict[str, torch.Tensor], source: torch.Tensor) -> None:
    """Swaps in new parameter tensors, carrying Adam moments over for surviving Gaussians (new ones start cold)."""
    new_rows = source < 0
    src = source.clamp_min(0)
    for name, value in values.items():
        old = getattr(avatar, name)
        new = torch.nn.Parameter(value.contiguous())
        state = opt.state.pop(old, None)
        for group in opt.param_groups:
            group["params"] = [new if p is old else p for p in group["params"]]
        if state:
            moved = {}
            for key, v in state.items():
                if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == old.shape[0]:
                    v = v[src].clone()
                    v[new_rows] = 0
                moved[key] = v
            opt.state[new] = moved
        setattr(avatar, name, new)

