"""Datasets written by likeness-capture (real footage) or synthetic.html (see src/dataset.ts for the format)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image


@dataclass
class Frame:
    R_wc: torch.Tensor  # (3, 3)
    t_wc: torch.Tensor  # (3,)
    fx: float
    fy: float
    cx: float
    cy: float
    weights: torch.Tensor  # (E,)
    image: torch.Tensor  # (H, W, 4) uint8, alpha = mask
    split: str
    file: str
    source_index: int | None = None  # the source video frame (likeness-capture); None if unknown


@dataclass
class Dataset:
    source: str
    width: int
    height: int
    expression_names: list[str]
    identity: torch.Tensor
    frames: list[Frame]

    def split(self, name: str) -> list[Frame]:
        return [f for f in self.frames if f.split == name]


def load_dataset(folder: str | Path, expression_names: list[str], device: torch.device | str) -> Dataset:
    folder = Path(folder)
    meta = json.loads((folder / "frames.json").read_text())
    names = meta["expressionNames"]
    # Reorder weights to the model's expression order (they normally match).
    order = [names.index(n) if n in names else -1 for n in expression_names]
    frames = []
    for f in meta["frames"]:
        img = Image.open(folder / f["file"]).convert("RGBA")
        if img.size != (meta["width"], meta["height"]):
            raise ValueError(f"{f['file']} is {img.size}, expected {meta['width']}x{meta['height']}")
        w = np.asarray(f["weights"], dtype=np.float32)
        weights = np.asarray([w[i] if i >= 0 else 0.0 for i in order], dtype=np.float32)
        frames.append(
            Frame(
                R_wc=torch.tensor(f["R_wc"], dtype=torch.float32, device=device).reshape(3, 3),
                t_wc=torch.tensor(f["t_wc"], dtype=torch.float32, device=device),
                fx=float(f["fx"]), fy=float(f["fy"]), cx=float(f["cx"]), cy=float(f["cy"]),
                weights=torch.from_numpy(weights).to(device),
                image=torch.from_numpy(np.array(img)).to(device),
                split=f.get("split", "train"),
                file=f["file"],
                source_index=f.get("source_index"),
            )
        )
    return Dataset(
        source=meta.get("source", "synthetic"),
        width=meta["width"],
        height=meta["height"],
        expression_names=names,
        identity=torch.tensor(meta.get("identity", []), dtype=torch.float32, device=device),
        frames=frames,
    )
