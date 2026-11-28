"""README figure: held-out frames (top) and the avatar's renders of them (bottom).

Needs a run trained with --dump-test. Frames are picked to span the head poses in the held-out set.

    uv run python tools/held_out_figure.py ../data/me ../runs/me/renders ../docs/images/held-out.jpg --frames 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

TILE = 384


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("renders", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--crop", type=float, default=0.8, help="central fraction of each frame (height and width) to show")
    a = ap.parse_args()
    meta = json.loads((a.dataset / "frames.json").read_text())
    test = [f for f in meta["frames"] if f.get("split") == "test" and (a.renders / f["file"]).exists()]
    if not test:
        raise SystemExit(f"no held-out frames with renders in {a.renders} (train with --dump-test on a dataset "
                         "with test frames)")
    # Spread over head yaw (R_wc row-major: the face's direction in camera space is the third column).
    yaw = np.array([np.arctan2(f["R_wc"][2], -f["R_wc"][8]) for f in test])
    picks = [test[i] for i in np.argsort(yaw)[np.linspace(0, len(test) - 1, a.frames).round().astype(int)]]
    top, bottom = [], []
    for f in picks:
        rgba = np.asarray(Image.open(a.dataset / f["file"]).convert("RGBA")).astype(np.float32) / 255
        gt = rgba[..., :3] * rgba[..., 3:]  # on black, like the renders
        pred = np.asarray(Image.open(a.renders / f["file"]).convert("RGB")).astype(np.float32) / 255
        h, w = gt.shape[:2]
        my, mx = round(h * (1 - a.crop) / 2), round(w * (1 - a.crop) / 2)
        for img, row in ((gt, top), (pred, bottom)):
            crop = img[my:h - my, mx:w - mx]
            size = (round(TILE * crop.shape[1] / crop.shape[0]), TILE)  # TILE px tall, aspect kept
            tile = Image.fromarray((crop * 255).round().astype(np.uint8)).resize(size, Image.LANCZOS)
            row.append(np.asarray(tile))
    grid = np.concatenate([np.concatenate(top, 1), np.concatenate(bottom, 1)], 0)
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(a.dest, quality=90)
    print(f"wrote {a.dest} ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    main()
