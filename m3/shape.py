"""B2 box-shape check: a person box should have a normal height/width ratio.

Boxes cut off at the image border are skipped. The allowed range is the 1st-99th
percentile of ground-truth boxes on the development slice.

    python -m m3.shape
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "mot_pipeline (Object_Detection + Tracking)"
sys.path[:0] = [str(ROOT), str(PIPELINE)]

BOUNDS = ROOT / "docs" / "m3" / "shape_bounds.json"
MARGIN = 2.0


def at_border(x1, y1, x2, y2, width, height, margin=MARGIN):
    return x1 <= margin or y1 <= margin or x2 >= width - margin or y2 >= height - margin


def calibrate(margin=MARGIN):
    import numpy as np
    from common import load_sequence
    from slices import GUIDE_SEQUENCES, slice_dataset_root
    ratios = []
    root = slice_dataset_root("development")
    for name in GUIDE_SEQUENCES:
        seq = load_sequence(root, name)
        for line in (seq.directory / "gt" / "gt.txt").read_text(encoding="utf-8").split():
            v = line.split(",")
            left, top, w, h = map(float, v[2:6])
            if int(float(v[6])) != 1 or int(float(v[7])) != 1 or w <= 0 or h <= 0:
                continue
            if at_border(left, top, left + w, top + h, seq.width, seq.height, margin):
                continue
            ratios.append(h / w)
    lo, hi = (float(x) for x in np.percentile(ratios, [1, 99]))
    bounds = {"ratio_min": lo, "ratio_max": hi, "margin_px": margin, "fit_boxes": len(ratios),
              "fit_on": "development slice GT pedestrians (02/04/09 first halves), not at the border"}
    BOUNDS.parent.mkdir(parents=True, exist_ok=True)
    BOUNDS.write_text(json.dumps(bounds, indent=2) + "\n", encoding="utf-8")
    return bounds


def load_bounds():
    if BOUNDS.is_file():
        return json.loads(BOUNDS.read_text(encoding="utf-8"))
    return calibrate()


def check(boxes, width, height, bounds):
    """Returns (checked, passed) for boxes not cut off at the border."""
    checked = passed = 0
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0 or at_border(x1, y1, x2, y2, width, height, bounds["margin_px"]):
            continue
        checked += 1
        passed += bounds["ratio_min"] <= h / w <= bounds["ratio_max"]
    return checked, passed


if __name__ == "__main__":
    print(json.dumps(calibrate(), indent=2))
