"""Checks binding.py and writes tests/fixtures/binding.json, which tests/binding.test.ts checks
src/binding.ts against, so the trainer and the browser viewer place Gaussians identically.

    uv run python tests/test_binding.py
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from likeness_splat.binding import matrix_to_quat, place, quat_mul, triangle_frames

torch.manual_seed(0)
failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(f"{'ok  ' if ok else 'FAIL'} {name}{f' ({detail})' if detail else ''}")
    failures += not ok


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


verts = torch.randn(40, 3, dtype=torch.float64) * 0.05
tris = torch.randint(0, 40, (30, 3))
tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
centre, R, k = triangle_frames(verts, tris)
eye = torch.eye(3, dtype=torch.float64)
check("triangle frames are rotations", torch.allclose(R.transpose(1, 2) @ R, eye.expand_as(R), atol=1e-9)
      and torch.allclose(torch.linalg.det(R), torch.ones(len(R), dtype=torch.float64), atol=1e-9))
check("quaternion of a frame reproduces it", torch.allclose(quat_to_matrix(matrix_to_quat(R)), R, atol=1e-9))
qa, qb = F.normalize(torch.randn(10, 4, dtype=torch.float64), dim=-1), F.normalize(torch.randn(10, 4, dtype=torch.float64), dim=-1)
check("quat_mul composes rotations", torch.allclose(quat_to_matrix(quat_mul(qa, qb)), quat_to_matrix(qa) @ quat_to_matrix(qb), atol=1e-9))

n = 50
tri = torch.randint(0, len(tris), (n,))
mean = torch.randn(n, 3, dtype=torch.float64) * 0.5
quat = F.normalize(torch.randn(n, 4, dtype=torch.float64), dim=-1)
scale = torch.rand(n, 3, dtype=torch.float64) * 0.6 + 0.05
means, quats, scales = place(centre, R, k, tri, mean, quat, scales := scale)
M = quat_to_matrix(quats) @ torch.diag_embed(scales)
cov = M @ M.transpose(1, 2)
# Same covariance via the local-covariance route the viewer uses: k^2 R (rot(q) S^2 rot(q)^T) R^T.
L = quat_to_matrix(quat) @ torch.diag_embed(scale)
cov_local = L @ L.transpose(1, 2)
cov_viewer = (k[tri] ** 2)[:, None, None] * R[tri] @ cov_local @ R[tri].transpose(1, 2)
check("world covariance = k^2 R C_local R^T", torch.allclose(cov, cov_viewer, atol=1e-12))

upper = lambda c: torch.stack([c[:, 0, 0], c[:, 0, 1], c[:, 0, 2], c[:, 1, 1], c[:, 1, 2], c[:, 2, 2]], -1)  # noqa: E731
fixture = {
    "verts": verts.flatten().tolist(), "tris": tris.flatten().tolist(),
    "tri": tri.tolist(), "mean": mean.flatten().tolist(), "quat": quat.flatten().tolist(), "scale": scale.flatten().tolist(),
    "expect": {"centre": centre.flatten().tolist(), "rot": R.transpose(1, 2).flatten().tolist(), "k": k.tolist(),
               "means": means.flatten().tolist(), "cov": upper(cov).flatten().tolist()},
}
out = Path(__file__).resolve().parents[2] / "tests/fixtures/binding.json"
text = json.dumps(fixture)
if not out.exists() or out.read_text() != text:  # only when it changed, so a test run leaves the tree clean
    out.write_text(text)
    print(f"wrote {out}")

# A tiny avatar file for tests/format.test.ts.
import numpy as np  # noqa: E402

from likeness_splat.export import write_avatar  # noqa: E402

import tempfile  # noqa: E402

tiny = out.parent / "tiny.lsplat"
tmp = Path(tempfile.mkdtemp()) / "tiny.lsplat"
write_avatar(
    tmp, triangle_count=7, tri=np.array([0, 3, 6]), mean=np.arange(9).reshape(3, 3) / 10,
    quat=np.tile([1.0, 0, 0, 0], (3, 1)), scale=np.full((3, 3), 0.5), color=np.array([[1.0, 0.5, 0]] * 3),
    opacity=np.array([0.0, 0.5, 1.0]), identity=[0.25], expression_names=["jawOpen"], parts=["face"],
    sh1=np.arange(27, dtype=np.float32).reshape(3, 3, 3) / 260 - 0.05,
    filter3d=np.array([0.001, 0.002, 0.0]),
    dyn=np.arange(36, dtype=np.float32).reshape(3, 4, 3) / 700 - 0.02,
    extra={"expressionCorrection": {"gain": [1.5], "bias": [-0.1]}, "camera": {"fovY": 12.5, "distance": 1.5},
           "dynamicColor": {"map": [[0.5], [0.0], [0.0], [-0.5]]}},
)
if not tiny.exists() or tiny.read_bytes() != tmp.read_bytes():
    tiny.write_bytes(tmp.read_bytes())
    print(f"wrote {tiny}")
raise SystemExit(1 if failures else 0)
