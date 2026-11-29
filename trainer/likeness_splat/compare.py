"""Compare training runs on their held-out face scores (from likeness-capture's held-out frames).

    likeness-splat-compare runs/a runs/b runs/c
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from likeness_capture.evaluate import table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="trainer output folders (each with metrics.json)")
    args = ap.parse_args()
    results = {}
    for run in args.runs:
        path = run / "metrics.json"
        if not path.is_file():
            raise SystemExit(f"{run}: no metrics.json; is it a finished likeness-splat-train --out folder?")
        metrics = json.loads(path.read_text())
        if "face" not in metrics:
            raise SystemExit(f"{run}: no held-out face scores; capture with likeness-capture (holdout > 0)")
        results[str(run)] = metrics["face"]
    print(table(results))


if __name__ == "__main__":
    main()
