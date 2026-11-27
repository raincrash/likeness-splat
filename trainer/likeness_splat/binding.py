"""Gaussians bound to mesh triangles. Must match src/binding.ts exactly (see the definitions there).

    triangle (A, B, C):  T = (A + B + C) / 3,  e0 = normalize(B - A),  n = normalize((B - A) x (C - A)),
                         e1 = n x e0,  R = [e0 e1 n] (columns),  k = sqrt(|(B - A) x (C - A)| / 2)
    Gaussian (m, q, s):  mean = T + k R m,  rotation = R rot(q),  scale = k s
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def triangle_frames(verts: torch.Tensor, tris: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """verts (V, 3), tris (T, 3) -> centre (T, 3), R (T, 3, 3) with columns e0 e1 n, k (T,)."""
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    u, v = b - a, c - a
    cross = torch.linalg.cross(u, v, dim=-1)
    area2 = cross.norm(dim=-1)
    n = cross / area2.clamp_min(1e-12)[:, None]
    e0 = u / u.norm(dim=-1).clamp_min(1e-12)[:, None]
    e1 = torch.linalg.cross(n, e0, dim=-1)
    R = torch.stack([e0, e1, n], dim=-1)
    return (a + b + c) / 3, R, torch.sqrt(area2 / 2)


def matrix_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) -> unit quaternions (..., 4), (w, x, y, z), w >= 0."""
    m = R
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    # Four candidate solutions; pick the numerically largest denominator per matrix.
    cand = torch.stack(
        [
            torch.stack([1 + trace, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1),
            torch.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0]], -1),
            torch.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 1, 2] + m[..., 2, 1]], -1),
            torch.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1),
        ],
        dim=-2,
    )  # (..., 4 candidates, 4)
    diag = torch.stack([1 + trace, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                        1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1)
    best = diag.argmax(dim=-1)
    q = torch.gather(cand, -2, best[..., None, None].expand(*best.shape, 1, 4)).squeeze(-2)
    q = F.normalize(q, dim=-1)
    return torch.where(q[..., :1] < 0, -q, q)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of (w, x, y, z) quaternions: rotation a after b."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def place(
    centre: torch.Tensor,
    R: torch.Tensor,
    k: torch.Tensor,
    tri: torch.Tensor,
    mean_local: torch.Tensor,
    quat_local: torch.Tensor,
    scale_local: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Model-space means (N, 3), unit quats (N, 4, w x y z) and scales (N, 3) of bound Gaussians."""
    Rt, kt = R[tri], k[tri]
    means = centre[tri] + kt[:, None] * torch.einsum("nij,nj->ni", Rt, mean_local)
    quats = quat_mul(matrix_to_quat(Rt), F.normalize(quat_local, dim=-1))
    return means, quats, kt[:, None] * scale_local
