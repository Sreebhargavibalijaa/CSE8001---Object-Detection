"""Load traces for M3 with seeded Poisson arrivals.

ramp (T4): 0.2 x C1 up to 34.9 frames/s over 5 minutes, then back down (10 minutes)
bursty (B1): 0.3 x C1 with four 60 s spikes to 34.9 frames/s
drift (B2): steady 0.5 x C1; halfway the streams change to the moving-camera videos

    python -m m3.trace ramp
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAPACITY = ROOT / "docs" / "profile" / "capacity_table.json"
TRACES = ROOT / "runs" / "traces"
PEAK = 34.9
DEFAULT_SEED = 8001
MOVING = ("MOT17-05-FRCNN", "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN")


def c1_value():
    try:
        return float(json.loads(CAPACITY.read_text(encoding="utf-8"))["c1_frames_per_s"])
    except (OSError, KeyError, ValueError):
        return 8.7


def ramp(c1, peak=PEAK, total_s=600.0, start_frac=0.2):
    low, half = start_frac * c1, total_s / 2.0

    def rate(t):
        if t <= half:
            return low + (peak - low) * t / half
        return low + (peak - low) * max(0.0, total_s - t) / half

    return rate, {"kind": "ramp", "low_fps": low, "peak_fps": peak, "total_s": total_s,
                  "description": f"linear {low:.2f} -> {peak:.1f} frames/s over {half:.0f} s, then back"}


def bursty(c1, seed, peak=PEAK, total_s=600.0, base_frac=0.3, spikes=4, spike_s=60.0, gap_s=30.0):
    rng = np.random.default_rng(seed + 1)
    starts = []
    for _ in range(100000):
        if len(starts) == spikes:
            break
        s = float(rng.uniform(gap_s, total_s - spike_s - gap_s))
        if all(abs(s - o) >= spike_s + gap_s for o in starts):
            starts.append(round(s, 1))
    if len(starts) < spikes:
        raise RuntimeError("could not place the spikes; shorten them or lengthen the trace")
    starts.sort()
    base = base_frac * c1

    def rate(t):
        return peak if any(s <= t < s + spike_s for s in starts) else base

    return rate, {"kind": "bursty", "base_fps": base, "peak_fps": peak, "total_s": total_s,
                  "spike_starts_s": starts, "spike_s": spike_s}


def drift(c1, total_s=600.0, frac=0.5):
    level = frac * c1
    return (lambda t: level), {"kind": "drift", "rate_fps": level, "total_s": total_s, "switch_s": total_s / 2,
                               "before": "test slice 02/04/09 (static camera)",
                               "after": "MOT17 train 05/10/11/13 (moving camera)",
                               "moving_sequences": list(MOVING)}


def poisson_arrivals(rate_fn, total_s, seed, rate_max):
    """Poisson arrivals with a changing rate (thinning)."""
    rng = np.random.default_rng(seed)
    t, out = 0.0, []
    while True:
        t += rng.exponential(1.0 / rate_max)
        if t >= total_s:
            return out
        if rng.random() * rate_max <= rate_fn(t):
            out.append(round(t, 6))


def build(kind, seed=DEFAULT_SEED, c1=None, total_s=600.0, rate=None, regular=False):
    c1 = c1_value() if c1 is None else c1
    if kind == "steady":
        level = float(rate)
        rate_fn, meta = (lambda t: level), {"kind": "steady", "rate_fps": level, "total_s": total_s}
    elif kind == "ramp":
        rate_fn, meta = ramp(c1, total_s=total_s)
    elif kind == "bursty":
        rate_fn, meta = bursty(c1, seed, total_s=total_s)
    else:
        rate_fn, meta = drift(c1, total_s=total_s)
    rate_max = max(rate_fn(t / 10.0) for t in range(int(total_s * 10) + 1)) * 1.001 + 1e-9
    if regular and kind == "steady":
        arrivals = [round(i / float(rate), 6) for i in range(int(float(rate) * total_s))]
        meta["arrivals"] = "evenly spaced (as in the T2 probes)"
    else:
        arrivals = poisson_arrivals(rate_fn, total_s, seed, rate_max=rate_max)
        meta["arrivals"] = "Poisson"
    meta.update({"seed": seed, "c1_fps": c1, "frames": len(arrivals),
                 "rate_curve": [[t, round(rate_fn(t), 4)] for t in range(int(total_s) + 1)]})
    return {"meta": meta, "arrivals_s": arrivals}


def save(trace, path=None):
    path = Path(path) if path else TRACES / f"{trace['meta']['kind']}_seed{trace['meta']['seed']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace) + "\n", encoding="utf-8")
    return path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["ramp", "bursty", "drift"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--c1", type=float, default=None, help="default: capacity_table.json, else 8.7")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    trace = build(args.kind, args.seed, args.c1)
    path = save(trace, args.out)
    meta = trace["meta"]
    print(f"{meta['kind']}: {meta['frames']} frames over {meta['total_s']:.0f} s, seed {meta['seed']}, "
          f"C1 {meta['c1_fps']:.2f} -> {path}")


if __name__ == "__main__":
    main()
