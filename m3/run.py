"""M3 experiments (make m3): the three T4 runs on the ramp trace, then all figures.

    python -m m3.run                    # optimizer, static-high and static-low
    python -m m3.run --trace bursty     # bonus B1
    python -m m3.run --trace drift      # bonus B2
    python -m m3.run --only analyze     # only redo tables and figures
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from m3 import analyze, trace as trace_mod  # noqa: E402
from m3.optimizer import CAPACITY, Policy, capacity_fn, choose_1280_cores, load_capacity  # noqa: E402

RUNS = ROOT / "runs"


def run_mode(mode, trace, trace_kind, args, slo_s):
    from m3 import cluster, player
    from m3 import planner
    run_dir = RUNS / f"{trace_kind}_{mode}"
    calibration = planner.calibration_id()
    if args.resume and (run_dir / "frames.csv").is_file():
        done = json.loads((run_dir / "meta.json").read_text(encoding="utf-8")).get("calibration")
        if done == calibration:
            print(f"== {mode}: already done with this calibration ({run_dir}); skipping")
            return
        print(f"== {mode}: {run_dir} is from an earlier calibration; running it again")
    caps, _ = load_capacity(CAPACITY)
    poisson = planner.load()
    # same 1280 px replica size as the optimizer
    cores1280, max1280, _ = choose_1280_cores(caps, args.budget, cluster.detector_room(), poisson)
    if mode == "static-low":
        config = ("640", 5)
    elif mode == "static-high":
        config = ("1280", args.budget // cores1280)
    else:
        # start the optimizer at the size its rules pick for the starting rate
        curve = trace["meta"].get("rate_curve") or [[0, sum(1 for t in trace["arrivals_s"] if t < 30.0) / 30.0]]
        start_rate = float(curve[0][1])
        policy = Policy(capacity_fn(caps, poisson, cores1280), cores1280, args.budget, max1280=max1280)
        config = policy.decide(start_rate * policy.headroom)
        print(f"== optimizer: trace starts at {start_rate:.2f} frames/s -> start at {config[0]} px x{config[1]}",
              flush=True)
    print(f"\n== {mode}: start from detect-{config[0]} x{config[1]} (1280 px replicas: {cores1280} cores)", flush=True)
    if run_dir.exists():
        run_dir.rename(run_dir.with_name(f"{run_dir.name}.old{int(time.time())}"))
    run_dir.mkdir(parents=True)
    cluster.prepare_initial(*config, cores_1280=cores1280)
    optimizer = None
    if mode == "optimizer":
        cmd = [sys.executable, "-m", "m3.optimizer", "--run-dir", str(run_dir), "--interval", str(args.interval),
               "--budget", str(args.budget)]
        optimizer = subprocess.Popen(cmd, cwd=ROOT, stdout=open(run_dir / "optimizer_stdout.log", "w"),
                                     stderr=subprocess.STDOUT)
    time.sleep(args.settle)
    try:
        summary = player.play(run_dir, trace, slo_s, args.deadline,
                              extra_meta={"mode": mode, "initial_config": list(config),
                                          "cores_1280": cores1280, "budget": args.budget,
                                          "calibration": calibration},
                              cooldown_s=args.cooldown if mode == "optimizer" else 0.0)
    finally:
        if optimizer is not None:
            optimizer.terminate()
            optimizer.wait(timeout=60)
    print(f"== {mode}: {json.dumps(summary)}", flush=True)


def run_check(res, replicas, rate, args, slo_s):
    """Short steady run at one fixed configuration (used by m3.calibrate)."""
    from m3 import cluster, player
    caps, _ = load_capacity(CAPACITY)
    cores1280 = args.cores or choose_1280_cores(caps, args.budget)[0]
    print(f"== check: detect-{res} x{replicas} at {rate:g} frames/s for {args.check_seconds:.0f} s"
          + (f" (1280 px replicas: {cores1280} cores)" if res == "1280" else ""), flush=True)
    cluster.prepare_initial(res, int(replicas), cores_1280=cores1280 if res == "1280" else None)
    time.sleep(5)
    trace = trace_mod.build("steady", seed=args.seed, rate=float(rate), total_s=args.check_seconds,
                            regular=args.regular)
    kind = "regular" if args.regular else "poisson"
    run_dir = RUNS / "checks" / f"{res}x{replicas}_{float(rate):g}fps_{kind}_{int(time.time())}"
    player.play(run_dir, trace, slo_s, args.deadline,
                extra_meta={"mode": "check", "config": [res, int(replicas)],
                            "cores": 1 if res == "640" else cores1280})
    result = analyze.breakdown(run_dir)
    print(f"== check result detect-{res} x{replicas} @ {rate:g} fps, {trace['meta']['arrivals']} arrivals: "
          + json.dumps(result), flush=True)
    if args.result_file:
        Path(args.result_file).write_text(json.dumps({**result, "run_dir": str(run_dir)}) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", default="ramp", choices=["ramp", "bursty", "drift"])
    parser.add_argument("--seed", type=int, default=trace_mod.DEFAULT_SEED)
    parser.add_argument("--modes", nargs="+", default=None, choices=list(analyze.MODES),
                        help="default: all three (drift: optimizer only)")
    parser.add_argument("--only", choices=["runs", "analyze"], default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--interval", type=float, default=15.0)
    parser.add_argument("--deadline", type=float, default=1.0)
    parser.add_argument("--settle", type=float, default=20.0)
    parser.add_argument("--cooldown", type=float, default=120.0,
                        help="optimizer run: keep recording this long after the trace ends (not in T4 metrics)")
    parser.add_argument("--check", nargs=3, metavar=("RES", "REPLICAS", "RATE"),
                        help="quick steady check of one configuration, e.g. --check 1280 1 3")
    parser.add_argument("--check-seconds", type=float, default=60.0)
    parser.add_argument("--regular", action="store_true", help="check: evenly spaced arrivals instead of Poisson")
    parser.add_argument("--cores", type=int, default=None, help="check: cores per 1280 px replica")
    parser.add_argument("--result-file", default=None, help="check: also write the result JSON here")
    args = parser.parse_args()
    if args.check:
        slo_s = float(json.loads((ROOT / "docs" / "sla.json").read_text(encoding="utf-8"))["slo_p95_s"])
        res, replicas, rate = args.check
        run_check(str(res), int(replicas), float(rate), args, slo_s)
        return
    if args.modes is None:
        # B2 uses a fixed 640 px x5 so only the camera changes
        args.modes = ["static-low"] if args.trace == "drift" else list(analyze.MODES)
    slo_s = float(json.loads((ROOT / "docs" / "sla.json").read_text(encoding="utf-8"))["slo_p95_s"])
    if args.only != "analyze":
        from m3 import planner
        if not planner.calibration_id():
            raise SystemExit("capacities not validated yet: run `make calibrate` first")
        path = trace_mod.TRACES / f"{args.trace}_seed{args.seed}.json"
        trace = trace_mod.load(path) if path.is_file() else trace_mod.build(args.trace, args.seed)
        trace_mod.save(trace, path)
        print(f"trace {path}: {trace['meta']['frames']} frames, C1 {trace['meta']['c1_fps']:.2f}")
        for mode in args.modes:
            run_mode(mode, trace, args.trace, args, slo_s)
    if args.only != "runs":
        analyze.analyze(args.trace, RUNS)


if __name__ == "__main__":
    main()
