"""Capacity of n detector replicas under Poisson arrivals.

Uses the service times measured by the calibration checks and simulates n replicas
with Poisson arrivals (each frame goes to the least busy replica). The capacity is
the highest rate where the detector p95 stays under the SLO minus 40 ms (left for
the tracker).

    python -m m3.planner
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "runs" / "checks"
OUT_JSON = ROOT / "docs" / "profile" / "capacity_poisson.json"
OUT_MD = ROOT / "docs" / "profile" / "capacity_poisson.md"
SLA = ROOT / "docs" / "sla.json"
MAX_N = {"640@1": 12, "1280@2": 6, "1280@3": 4}


def service_samples(checks=CHECKS):
    """Service time samples for each (res, cores), from the busiest check."""
    found = {}
    rank = {}
    for run in sorted(checks.glob("*_regular_*")):
        meta_path, frames_path = run / "meta.json", run / "frames.csv"
        if not (meta_path.is_file() and frames_path.is_file()):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        res, replicas = (meta.get("config") or [None, None])[:2]
        if res is None:
            continue
        cores = int(meta.get("cores") or (2 if str(res) == "1280" else 1))
        with frames_path.open(newline="", encoding="utf-8") as handle:
            rows = [r for r in csv.DictReader(handle) if r["status"] == "ok"]
        samples = np.array([float(r["t_det"]) - float(r["t_sched"]) for r in rows])
        key = (str(res), cores)
        if len(samples) >= 50 and int(replicas) >= rank.get(key, 0):  # newest wins ties
            found[key] = (samples, run.name)
            rank[key] = int(replicas)
    return found


def p95_latency(rate, n, samples, frames=12000, seed=11, warmup=500):
    """Simulated p95 detector latency of n replicas at a given rate."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1.0 / rate, frames))
    service = rng.choice(samples, frames)
    free = [0.0] * n
    pending = [[] for _ in range(n)]
    latency = np.empty(frames)
    rr = 0
    for i in range(frames):
        now = arrivals[i]
        best, best_count = None, None
        for j in range(n):
            k = (rr + j) % n
            queue = pending[k]
            while queue and queue[0] <= now:
                queue.pop(0)
            if best_count is None or len(queue) < best_count:
                best, best_count = k, len(queue)
        rr += 1
        done = max(now, free[best]) + service[i]
        free[best] = done
        pending[best].append(done)
        latency[i] = done - now
    return float(np.percentile(latency[warmup:], 95))


def capacity(n, samples, budget_s, iters=13):
    if p95_latency(0.02, n, samples, frames=2000) > budget_s:
        return 0.0
    lo, hi = 0.0, n / float(np.mean(samples))
    for _ in range(iters):
        mid = (lo + hi) / 2
        if p95_latency(mid, n, samples) <= budget_s:
            lo = mid
        else:
            hi = mid
    return lo


def plan(tracker_allowance_ms=40.0, checks=CHECKS):
    sla = json.loads(SLA.read_text(encoding="utf-8"))
    budget_s = float(sla["slo_p95_s"]) - tracker_allowance_ms / 1000.0
    samples = service_samples(checks)
    if not samples:
        raise SystemExit(f"no evenly spaced check runs under {checks}: run `make calibrate` first")
    configs = {}
    for (res, cores), (values, run) in sorted(samples.items()):
        key = f"{res}@{cores}"
        caps = {}
        for n in range(1, MAX_N.get(key, 6) + 1):
            caps[n] = round(capacity(n, values, budget_s), 3)
            print(f"  {key} x{n}: {caps[n]:.2f} frames/s", flush=True)
        configs[key] = {"resolution": res, "cores_per_replica": cores, "service_from": run,
                        "service_p50_ms": round(1000 * float(np.percentile(values, 50)), 1),
                        "service_p95_ms": round(1000 * float(np.percentile(values, 95)), 1),
                        "evenly_spaced_max_fps": round(1.0 / float(np.mean(values)), 2),
                        "capacity_fps": caps}
    out = {"budget_ms": round(budget_s * 1000, 1), "slo_ms": round(float(sla["slo_p95_s"]) * 1000, 1),
           "tracker_allowance_ms": tracker_allowance_ms, "arrivals": "Poisson",
           "dispatch": "fewest frames in flight, ties round-robin", "configs": configs}
    save(out)
    print(f"wrote {OUT_JSON}")
    return out


def save(out, path_json=OUT_JSON, path_md=OUT_MD):
    """Write capacity_poisson.json and .md."""
    path_json, path_md = Path(path_json), Path(path_md)
    path_json.parent.mkdir(parents=True, exist_ok=True)
    path_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    configs = out["configs"]
    top = max(len(c["capacity_fps"]) for c in configs.values())
    validated = bool(out.get("calibration_id"))
    lines = [f"Capacity under Poisson arrivals (detector p95 <= {out['budget_ms']:.0f} ms = SLO "
             f"{out['slo_ms']:.0f} ms - {out['tracker_allowance_ms']:.0f} ms tracker allowance), frames/s by replicas"
             + ("; simulated capacity x the scale kept by the validation runs (m3.calibrate)" if validated
                else "; simulated, not yet validated (make calibrate)"), "",
             "| Config | Service p50 / p95 (ms) | Scale | " + " | ".join(f"x{n}" for n in range(1, top + 1)) + " |",
             "|---|---|---:|" + "---:|" * top]
    for key, c in configs.items():
        scale = float(c.get("scale", 1.0))
        caps = {int(n): float(v) for n, v in c["capacity_fps"].items()}
        cells = [f"{scale * caps[n]:.1f}" if n in caps else "" for n in range(1, top + 1)]
        lines.append(f"| {key} | {c['service_p50_ms']:.0f} / {c['service_p95_ms']:.0f} | {scale:.2f} | "
                     + " | ".join(cells) + " |")
    path_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def load(path=OUT_JSON):
    """{(res, cores): {n: capacity}} with the validation scale applied, or None."""
    if not Path(path).is_file():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {(c["resolution"], int(c["cores_per_replica"])):
            {int(n): float(v) * float(c.get("scale", 1.0)) for n, v in c["capacity_fps"].items()}
            for c in data["configs"].values()}


def calibration_id(path=OUT_JSON):
    """Id of the last successful calibration, or None."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("calibration_id")
    except (OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracker-allowance-ms", type=float, default=40.0)
    args = parser.parse_args()
    plan(args.tracker_allowance_ms)


if __name__ == "__main__":
    main()
