"""The avatar file read by the browser viewer (src/format.ts).

    "LSPLAT01"                 8 bytes magic
    uint32 little-endian       header length in bytes
    header                     UTF-8 JSON, padded with spaces to a multiple of 4 bytes
    arrays                     little-endian, at header["arrays"][name]["offset"] from the start of the data

header = {
  "version": 1, "count": N,
  "triangleCount": T,             bound triangles: the ICT triangles of "parts", part by part, in ict.json
                                  order (Gaussian.tri indexes this list)
  "identity": [...],              ICT identity coefficients the avatar was trained with
  "expressionNames": [...],       ICT expression order the avatar expects
  "parts": [...],                 ICT parts the Gaussians are bound to
  "arrays": { name: { "dtype", "offset", "shape" } }
}
arrays: tri uint32 (N), mean float32 (N, 3) local, quat float32 (N, 4) local, unit, w x y z,
        scale float32 (N, 3) local, linear, color uint8 (N, 3) sRGB, opacity uint8 (N),
        optional sh1 int8 (N, 3, 3): view-dependent colour, colour += A^T d with A = sh1 * header["sh1Scale"] / 127
        and d the unit direction from the camera to the Gaussian in model space (rows of A: d.x, d.y, d.z),
        optional filter3d float32 (N): Mip-Splatting 3D smoothing radius r in metres: add r^2 I to the
        Gaussian's model-space covariance and scale its opacity by sqrt(det(Sigma) / det(Sigma + r^2 I)).
        optional dyn int8 (N, K, 3): expression-dependent colour, colour += sum_k z_k D_k with
        D = dyn * header["dynScale"] / 127 and z = M w, M = header["dynamicColor"]["map"] (K x E) applied to the
        (corrected) expression weights w.
optional header["camera"] = {"fovY", "distance"}: the training lens (vertical field of view, degrees) and
camera distance (metres), for framing the avatar the way it was captured.
optional header["expressionCorrection"] = {"gain": [...], "bias": [...]}: apply w' = w * gain + bias to tracked
weights before posing.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"LSPLAT01"


def write_avatar(
    path: str | Path,
    *,
    triangle_count: int,
    tri: np.ndarray,
    mean: np.ndarray,
    quat: np.ndarray,
    scale: np.ndarray,
    color: np.ndarray,
    opacity: np.ndarray,
    identity: list[float],
    sh1: np.ndarray | None = None,
    filter3d: np.ndarray | None = None,
    dyn: np.ndarray | None = None,
    expression_names: list[str],
    parts: list[str],
    extra: dict | None = None,
) -> int:
    arrays = {
        "tri": np.ascontiguousarray(tri, dtype="<u4"),
        "mean": np.ascontiguousarray(mean, dtype="<f4"),
        "quat": np.ascontiguousarray(quat, dtype="<f4"),
        "scale": np.ascontiguousarray(scale, dtype="<f4"),
        "color": np.ascontiguousarray(np.clip(np.round(color * 255), 0, 255), dtype="u1"),
        "opacity": np.ascontiguousarray(np.clip(np.round(opacity * 255), 0, 255), dtype="u1"),
    }
    if filter3d is not None:
        arrays["filter3d"] = np.ascontiguousarray(filter3d, dtype="<f4")
    dyn_scale = None
    if dyn is not None:
        dyn_scale = float(np.abs(dyn).max()) or 1.0
        arrays["dyn"] = np.ascontiguousarray(np.clip(np.round(dyn / dyn_scale * 127), -127, 127), dtype="i1")
    sh1_scale = None
    if sh1 is not None:
        sh1_scale = float(np.abs(sh1).max()) or 1.0
        arrays["sh1"] = np.ascontiguousarray(np.clip(np.round(sh1 / sh1_scale * 127), -127, 127), dtype="i1")
    layout, offset = {}, 0
    for name, a in arrays.items():
        offset += (-offset) % 4
        layout[name] = {"dtype": {"<u4": "uint32", "<f4": "float32", "|u1": "uint8", "|i1": "int8"}[a.dtype.str],
                        "offset": offset, "shape": list(a.shape)}
        offset += a.nbytes
    header = {
        "version": 1,
        "count": int(tri.shape[0]),
        "triangleCount": int(triangle_count),
        "identity": [float(x) for x in identity],
        "expressionNames": list(expression_names),
        "parts": list(parts),
        "arrays": layout,
        **({"sh1Scale": sh1_scale} if sh1_scale is not None else {}),
        **({"dynScale": dyn_scale} if dyn_scale is not None else {}),
        **(extra or {}),
    }
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 4)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(hb)))
        f.write(hb)
        pos = 0
        for name, a in arrays.items():
            pad = layout[name]["offset"] - pos
            f.write(b"\0" * pad)
            f.write(a.tobytes())
            pos = layout[name]["offset"] + a.nbytes
    return 12 + len(hb) + pos
