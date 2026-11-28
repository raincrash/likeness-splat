"""The ICT-FaceKit face model in PyTorch, loaded through likeness-capture.

likeness-capture (the capture stage of the pipeline) ships the ICT files likeness converts and the NumPy
loader; this wraps them as tensors. Positions = neutral + sum_k id_k * identity_k + sum_e w_e * expression_e,
in metres, y up, face towards +z.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from likeness_capture.ict.model import load_ict as _load_ict_numpy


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


def load_ict(folder: str | Path | None = None, device: torch.device | str = "cpu") -> IctModel:
    """The ICT model as tensors. ``folder`` overrides the files bundled with likeness-capture."""
    m = _load_ict_numpy(folder)
    t = lambda x, dt=torch.float32: torch.from_numpy(np.array(x, copy=True)).to(device=device, dtype=dt)  # noqa: E731
    return IctModel(
        expression_names=list(m.expression_names),
        parts=m.parts,
        tris=t(m.tris.astype(np.int64), torch.long),
        neutral=t(m.neutral),
        identities=t(m.identities),
        expressions=t(m.expressions),
    )
