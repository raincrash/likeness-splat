"""The ICT-FaceKit face model as likeness ships it (ict.json + ict.bin), in PyTorch.

Mirrors likeness's IctModel: positions = neutral + sum_k id_k * identity_k + sum_e w_e * expression_e,
in metres, y up, face towards +z.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_DTYPES = {"float32": "<f4", "uint32": "<u4", "uint16": "<u2", "int16": "<i2", "int8": "i1"}


@dataclass
class IctModel:
    expression_names: list[str]
    parts: dict[str, dict]
    tris: torch.Tensor  # (T, 3) long
    neutral: torch.Tensor  # (V, 3)
    identities: torch.Tensor  # (I, V, 3)
    expressions: torch.Tensor  # (E, V, 3), dense

    @property
    def n_verts(self) -> int:
        return self.neutral.shape[0]

    def base(self, identity: torch.Tensor | None) -> torch.Tensor:
        """Neutral mesh with identity coefficients applied: (V, 3)."""
        if identity is None or identity.numel() == 0:
            return self.neutral
        k = min(identity.numel(), self.identities.shape[0])
        return self.neutral + torch.einsum("i,ivc->vc", identity[:k], self.identities[:k])

    def evaluate(self, base: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """base + sum_e w_e * expression_e. weights: (E,) or (B, E) -> (V, 3) or (B, V, 3)."""
        return base + torch.einsum("...e,evc->...vc", weights, self.expressions)

    def part_triangles(self, names: list[str]) -> torch.Tensor:
        """Indices (into tris) of the triangles of the named parts."""
        idx = []
        for name in names:
            if name not in self.parts:
                raise KeyError(f"ICT model has no part {name!r}; parts: {', '.join(self.parts)}")
            a, b = self.parts[name]["tris"]
            idx.append(torch.arange(a, b))
        return torch.cat(idx)


def load_ict(folder: str | Path, device: torch.device | str = "cpu") -> IctModel:
    folder = Path(folder)
    meta = json.loads((folder / "ict.json").read_text())
    buf = (folder / "ict.bin").read_bytes()

    def arr(name: str) -> np.ndarray:
        a = meta["arrays"][name]
        n = int(np.prod(a["shape"]))
        return np.frombuffer(buf, dtype=_DTYPES[a["dtype"]], count=n, offset=a["offset"]).reshape(a["shape"])

    n_v = meta["n_verts"]
    names = meta["expression_names"]
    ptr = arr("expr_ptr").astype(np.int64)
    index = arr("expr_index").astype(np.int64)
    delta = arr("expr_delta").astype(np.float32)
    expressions = np.zeros((len(names), n_v, 3), dtype=np.float32)
    for e, scale in enumerate(meta["expr_scales"]):
        a, b = ptr[e], ptr[e + 1]
        expressions[e, index[a:b]] = delta[a:b] * np.float32(scale)
    id_delta = arr("id_delta").astype(np.float32)
    identities = id_delta * np.asarray(meta["id_scales"], dtype=np.float32)[:, None, None]

    t = lambda x, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dt)  # noqa: E731
    return IctModel(
        expression_names=list(names),
        parts=meta["parts"],
        tris=t(arr("tris").astype(np.int64), torch.long),
        neutral=t(arr("neutral")),
        identities=t(identities),
        expressions=t(expressions),
    )
