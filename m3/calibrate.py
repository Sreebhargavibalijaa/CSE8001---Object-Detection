"""Check the capacities the optimizer uses (make calibrate).

1. measure: evenly spaced checks with all replicas busy give the service times
2. plan: simulate Poisson arrivals to get the capacity of n replicas (m3.planner)
3. validate: send real Poisson traffic at each planned capacity; if fewer than 95%
   of frames meet the SLO, lower that capacity and try again

    python -m m3.calibrate
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from m3 import planner, trace as trace_mod  # noqa: E402
from m3.optimizer import CAPACITY, capacity_fn, choose_1280_cores, load_capacity, replicas_for  # noqa: E402

VALIDATION_JSON = ROOT / "docs" / "profile" / "capacity_validation.json"
VALIDATION_MD = ROOT / "docs" / "profile" / "capacity_validation.md"
HEADROOM = 1.2
PASS_PCT = 95.0


def run_check(res, replicas, rate, cores, regular, seconds):
    """Run one m3.run --check in a new process."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        result_file = Path(tmp.name)
    cmd = [sys.executable, "-m", "m3.run", "--check", str(res), str(int(replicas)), f"{rate:.2f}",
           "--check-seconds", f"{seconds:.0f}", "--cores", str(int(cores)), "--result-file", str(result_file)]
    if regular:
        cmd.append("--regular")
    print("\n$ python " + " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    result = json.loads(result_file.read_text(encoding="utf-8"))
    result_file.unlink(missing_ok=True)
    return result


def measure_points(caps_t2, budget, util):
    """Service-time checks: (res, cores, replicas, rate)."""
    points = []
    for res, cores, replicas in (("640", 1, 6), ("1280", 2, budget // 2), ("1280", 3, budget // 3)):
        per_replica = caps_t2.get((res, cores))
        if not per_replica:
            raise SystemExit(f"no T2 capacity for {res} px at {cores} cores in {CAPACITY}: run `make t2` first")
        points.append((res, cores, replicas, round(util * replicas * per_replica, 1)))
    return points


def measure(args, runner=run_check):
    caps_t2, _ = load_capacity(CAPACITY)
    for res, cores, replicas, rate in measure_points(caps_t2, args.budget, args.util):
        print(f"\n== service times: {res} px x{replicas} ({cores} core(s) each), evenly spaced {rate:g} frames/s",
              flush=True)
        runner(res, replicas, rate, cores, True, args.measure_seconds)


def raw_table(data):
    return {(c["resolution"], int(c["cores_per_replica"])): {int(n): float(v) for n, v in c["capacity_fps"].items()}
            for c in data["configs"].values()}


def ramp_low():
    return trace_mod.ramp(trace_mod.c1_value())[1]["low_fps"]


def targets(caps_t2, table, budget, room, low):
    """Points to validate: (res, cores, replicas, rate), and the 1280 px choice."""
    fallback = {k: v for k, v in caps_t2.items() if k in table}
    cap640 = capacity_fn(fallback, table, 1)
    n640 = replicas_for(cap640, "640", trace_mod.PEAK * HEADROOM, budget) or budget
    points = [("640", 1, n640, cap640("640", n640))]
    choice = choose_1280_cores(fallback, budget, room, table)
    if choice:
        cores, nmax, reach = choice
        cap = capacity_fn(fallback, table, cores)
        points.append(("1280", cores, nmax, reach))
        n_start = replicas_for(cap, "1280", low * HEADROOM, nmax)
        if n_start and n_start != nmax:
            points.append(("1280", cores, n_start, cap("1280", n_start)))
    return points, choice


def validate(args, runner=run_check, room_fn=None):
    if room_fn is None:
        from m3 import cluster
        room_fn = cluster.detector_room
    data = json.loads(planner.OUT_JSON.read_text(encoding="utf-8"))
    raw = raw_table(data)
    scale = {key: 1.0 for key in raw}
    caps_t2, _ = load_capacity(CAPACITY)
    room, low = room_fn(), ramp_low()
    print(f"\n== validation: detector room on the node {room:g} cores, budget {args.budget}, "
          f"ramp {low:.2f} -> {trace_mod.PEAK} frames/s", flush=True)
    records, passed, lowered, given_up = [], {}, {}, set()
    choice, complete = None, False
    for _ in range(args.max_checks + 1):
        table = {key: {n: v * scale[key] for n, v in caps.items()} for key, caps in raw.items()}
        points, choice = targets(caps_t2, table, args.budget, room, low)
        todo = [p for p in points if (p[0], p[1]) not in given_up and p[3] > 0
                and passed.get(p[:3], -1.0) < round(p[3], 2) - 0.005]
        if not todo:
            complete = True
            break
        if len(records) >= args.max_checks:
            break
        res, cores, replicas, rate = todo[0]
        rate = round(rate, 2)
        seconds = min(args.max_seconds, max(args.seconds, args.min_frames / rate))
        key = (res, cores)
        print(f"\n== validate {res} px x{replicas} ({cores} core(s) each) at its capacity {rate:g} frames/s "
              f"(scale {scale[key]:.2f}), Poisson, {seconds:.0f} s", flush=True)
        r = runner(res, replicas, rate, cores, False, seconds)
        ok = float(r["within_slo_pct"]) >= PASS_PCT
        if ok:
            passed[(res, cores, replicas)] = max(passed.get((res, cores, replicas), -1.0), rate)
        else:
            lowered[key] = lowered.get(key, 0) + 1
            if lowered[key] > args.max_lowerings:
                given_up.add(key)
            else:
                step = args.step if float(r["within_slo_pct"]) >= args.big_miss_pct else args.big_step
                scale[key] = round(scale[key] * step, 4)
        records.append({"config": f"{res}@{cores}", "replicas": replicas, "rate_fps": rate, "seconds": round(seconds),
                        "passed": ok, "scale_after": scale[key], "run_dir": Path(r.get("run_dir", "")).name,
                        **{k: r.get(k) for k in ("frames", "timeouts", "within_slo_pct", "detect_p95_ms",
                                                 "tracker_p95_ms", "e2e_p95_ms")}})
        print(f"== {'PASS' if ok else 'MISS'}: {r['within_slo_pct']}% within the SLO (need {PASS_PCT:g}), "
              f"e2e p95 {r.get('e2e_p95_ms')} ms, detector p95 {r.get('detect_p95_ms')} ms, "
              f"tracker p95 {r.get('tracker_p95_ms')} ms" + ("" if ok else f"; {res}@{cores} scale -> {scale[key]:.2f}"),
              flush=True)

    for c in data["configs"].values():
        c["scale"] = scale[(c["resolution"], int(c["cores_per_replica"]))]
    ready = bool(complete and choice and not given_up and choice[2] >= low * HEADROOM)
    data["validation"] = {"pass_within_slo_pct": PASS_PCT, "step": args.step, "big_step": args.big_step,
                          "big_miss_pct": args.big_miss_pct, "checks": records,
                          "complete": complete, "given_up": sorted(f"{r}@{c}" for r, c in given_up)}
    data["calibration_id"] = time.strftime("%Y%m%d-%H%M%S") if ready else None
    planner.save(data)
    VALIDATION_JSON.write_text(json.dumps(data["validation"], indent=2) + "\n", encoding="utf-8")
    lines = ["Validation of the planned capacities with Poisson traffic at exactly that rate "
             f"(pass: >= {PASS_PCT:g} % of frames within the {data['slo_ms']:.0f} ms SLO end to end; "
             f"a miss lowers that configuration's capacities by {100 * (1 - args.step):.0f} %, "
             f"{100 * (1 - args.big_step):.0f} % if under {args.big_miss_pct:g} % were within)", "",
             "| # | Config | Replicas | Rate (frames/s) | Frames | Detector p95 (ms) | Tracker p95 (ms) "
             "| End-to-end p95 (ms) | Within SLO (%) | Result | Scale after |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for i, r in enumerate(records, 1):
        lines.append(f"| {i} | {r['config']} | {r['replicas']} | {r['rate_fps']:.2f} | {r['frames']} "
                     f"| {r['detect_p95_ms']} | {r['tracker_p95_ms']} | {r['e2e_p95_ms']} | {r['within_slo_pct']} "
                     f"| {'pass' if r['passed'] else 'miss'} | {r['scale_after']:.2f} |")
    VALIDATION_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    summary(args, data, choice, room, low, ready, complete, given_up, records)
    return ready


def mmss(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def summary(args, data, choice, room, low, ready, complete, given_up, records):
    print("\n== calibration summary", flush=True)
    table = planner.load()
    caps_t2, _ = load_capacity(CAPACITY)
    fallback = {k: v for k, v in caps_t2.items() if k in table}
    cap640 = capacity_fn(fallback, table, 1)
    n640 = replicas_for(cap640, "640", trace_mod.PEAK * HEADROOM, args.budget) or args.budget
    print(f"  640 px at the ramp peak ({trace_mod.PEAK} x {HEADROOM} = {trace_mod.PEAK * HEADROOM:.1f} frames/s "
          f"predicted): x{n640} ({cap640('640', n640):.1f} frames/s)")
    if choice:
        cores, nmax, reach = choice
        print(f"  1280 px replicas: {cores} cores each. Optimizer: up to x{nmax} ({nmax * cores} cores, room "
              f"left for the 640 px replicas during a switch), serving up to {reach:.1f} frames/s predicted")
        print(f"  static-high run: 1280 px x{args.budget // cores} ({args.budget // cores * cores} cores)")
        offered = reach / HEADROOM
        half = 300.0
        if offered > low:
            t_up = (offered - low) / (trace_mod.PEAK - low) * half
            t_back = 2 * half - t_up
            print(f"  ramp: the optimizer should switch 1280 -> 640 px when the offered rate passes about "
                  f"{offered:.1f} frames/s, around t = {max(0, t_up - 20):.0f}-{t_up + 30:.0f} s of the trace "
                  f"({mmss(max(0, t_up - 20))}-{mmss(t_up + 30)}), and back to 1280 px around t = {t_back + 60:.0f}-"
                  f"{t_back + 105:.0f} s ({mmss(t_back + 60)}-{mmss(t_back + 105)}; the trace ends at 600 s, "
                  f"the run keeps recording {args.cooldown:.0f} s more)")
    else:
        print("  1280 px: no replica count within the budget meets the SLO on this node")
    if ready:
        print(f"\nREADY (calibration {data['calibration_id']}). Next: make m3", flush=True)
    else:
        why = []
        if not complete:
            why.append(f"stopped after {len(records)} validation checks before every point passed")
        if given_up:
            why.append("still missing the SLO after the lowest scale: " + ", ".join(f"{r}@{c}" for r, c in given_up))
        if not choice or choice[2] < low * HEADROOM:
            why.append("1280 px cannot serve even the start of the ramp, so the optimizer would never use it")
        print("\nNOT READY: " + "; ".join(why) + ". Paste this summary.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["measure", "plan", "validate"], default=None)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--util", type=float, default=0.6, help="measure: share of each replica's T2 rate")
    parser.add_argument("--measure-seconds", type=float, default=120.0)
    parser.add_argument("--seconds", type=float, default=120.0, help="validate: at least this long")
    parser.add_argument("--min-frames", type=float, default=500.0, help="validate: and at least this many frames")
    parser.add_argument("--max-seconds", type=float, default=300.0)
    parser.add_argument("--step", type=float, default=0.9, help="validate: scale factor after a miss")
    parser.add_argument("--big-step", type=float, default=0.8, help="validate: factor after a big miss")
    parser.add_argument("--big-miss-pct", type=float, default=85.0, help="validate: big miss = under this %% within")
    parser.add_argument("--max-lowerings", type=int, default=6)
    parser.add_argument("--max-checks", type=int, default=14)
    parser.add_argument("--cooldown", type=float, default=120.0, help="for the summary: m3.run --cooldown")
    args = parser.parse_args()
    if args.only in (None, "measure"):
        measure(args)
    if args.only in (None, "plan"):
        planner.plan()
    if args.only in (None, "validate"):
        if not validate(args):
            sys.exit(2)


if __name__ == "__main__":
    main()
