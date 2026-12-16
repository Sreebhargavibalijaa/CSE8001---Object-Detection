"""T3: rule-based optimizer for the detector stage.

Every 15 s:
1. read the offered frame rate from Prometheus (max of the 15 s rate over the last minute)
2. predict the next rate as that max x 1.2
3. use 1280 px if it can serve the predicted rate within the 12-core budget, otherwise
   640 px; pick the fewest replicas from the capacity table
4. apply the change through the Kubernetes API. Scale up right away; scale down or
   switch back to 1280 px only after the lower rate lasted two intervals

    python -m m3.optimizer --run-dir runs/ramp_optimizer
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

CAPACITY = ROOT / "docs" / "profile" / "capacity_table.json"
RATE_QUERY = "max_over_time(sum(rate(mot_offered_frames_total[{rate}]))[{window}:{step}])"
MEAN_QUERY = "sum(rate(mot_offered_frames_total[{window}]))"


def load_capacity(path=CAPACITY):
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    caps = {}
    for row in table["variants"]:
        if row["variant"] == "yolo26n-pt-imgsz640" and row["cores_per_replica"] == 1:
            caps[("640", 1)] = row["frames_per_s_per_replica"]
        if row["variant"] == "yolo26n-pt-imgsz1280" and row["cores_per_replica"] >= 2:
            caps[("1280", row["cores_per_replica"])] = row["frames_per_s_per_replica"]
    if ("640", 1) not in caps:
        caps[("640", 1)] = float(table.get("c1_frames_per_s", 8.7))
    return caps, table


def capacity_fn(caps, poisson, cores1280):
    """capacity(res, n) in frames/s, from the calibrated table (or n x T2 if missing)."""
    def cap(res, n):
        key = (res, 1 if res == "640" else cores1280)
        if poisson and key in poisson and poisson[key]:
            table = poisson[key]
            if n in table:
                return table[n]
            top = max(table)
            step = table[top] - table.get(top - 1, 0.0)
            return table[top] + (n - top) * max(step, 0.0)
        return n * caps.get(key, 0.0)
    return cap


def replicas_for(cap, res, rate, limit):
    """Fewest replicas whose capacity covers rate, or None."""
    for n in range(1, int(limit) + 1):
        if cap(res, n) >= rate:
            return n
    return None


def max_1280_replicas(cores, cap, budget, room, margin=1.15):
    """Most 1280 px replicas that still leave room to switch to 640 px."""
    for n in range(int(budget // cores), 0, -1):
        need640 = replicas_for(cap, "640", margin * cap("1280", n), budget) or budget
        if n * cores + need640 <= room + 1e-6:
            return n
    return 0


def choose_1280_cores(caps, budget, room=None, poisson=None):
    """Cores per 1280 px replica (2 or 3): whichever serves the highest rate."""
    best = None
    options = {c for (r, c) in caps if r == "1280"} | {c for (r, c) in (poisson or {}) if r == "1280"}
    for cores in sorted(options):
        cap = capacity_fn(caps, poisson, cores)
        if cap("1280", 1) <= 0 and cap("1280", int(budget // cores)) <= 0:
            continue
        n = int(budget // cores) if room is None else max_1280_replicas(cores, cap, budget, room)
        reach = cap("1280", n) if n > 0 else 0.0
        if n > 0 and (best is None or reach > best[2] + 1e-9):
            best = (cores, n, reach)
    return best


class Policy:
    """The decision rules (no Kubernetes calls, so they are easy to test)."""

    def __init__(self, cap, cores1280, budget=12, headroom=1.2, down_intervals=2, max1280=None):
        self.cap, self.cores1280 = cap, cores1280
        self.max1280 = int(budget // cores1280) if max1280 is None else max1280
        self.budget, self.headroom, self.down_intervals = budget, headroom, down_intervals
        self.pending = []

    def decide(self, predicted):
        n = replicas_for(self.cap, "1280", predicted, min(self.max1280, self.budget // self.cores1280))
        if n is not None:
            return ("1280", n)
        n = replicas_for(self.cap, "640", predicted, self.budget)
        return ("640", n if n is not None else self.budget)

    def capacity(self, config):
        return self.cap(*config)

    @staticmethod
    def is_lower(target, current):
        """True if the change lowers capacity (fewer replicas, or 640 -> 1280)."""
        if target[0] == current[0]:
            return target[1] < current[1]
        return current[0] == "640" and target[0] == "1280"

    def step(self, observed_max, current):
        """Returns (predicted, desired, action, reason)."""
        predicted = observed_max * self.headroom
        desired = self.decide(predicted)
        if desired == current:
            self.pending.clear()
            return predicted, desired, None, "hold"
        if not self.is_lower(desired, current):
            self.pending.clear()
            return predicted, desired, desired, "more capacity: apply now"
        self.pending.append(predicted)
        if len(self.pending) < self.down_intervals:
            return predicted, desired, None, f"lower rate {len(self.pending)}/{self.down_intervals} intervals"
        target = self.decide(max(self.pending[-self.down_intervals:]))
        self.pending.clear()
        if target == current or not self.is_lower(target, current):
            return predicted, desired, None, "lower rate did not hold"
        return predicted, desired, target, f"lower rate held {self.down_intervals} intervals: apply"


def parse_seconds(text):
    text = str(text).strip()
    units = {"s": 1, "m": 60, "h": 3600}
    return int(float(text[:-1]) * units[text[-1]]) if text[-1] in units else int(float(text))


def trace_start(run_dir):
    """Start time of this run's trace, or None if it has not started."""
    try:
        return float(json.loads((Path(run_dir) / "trace_start.json").read_text(encoding="utf-8"))["t0_wall"])
    except (OSError, ValueError, KeyError):
        return None


class Exporter:
    def __init__(self, port):
        from prometheus_client import Counter, Gauge, start_http_server
        self.observed = Gauge("mot_optimizer_observed_max_rate", "Max 15 s offered rate over the last minute")
        self.mean = Gauge("mot_optimizer_mean_rate", "Mean offered rate over the last minute")
        self.predicted = Gauge("mot_optimizer_predicted_rate", "Predicted rate (observed max x headroom)")
        self.target_res = Gauge("mot_optimizer_target_resolution", "Resolution the rules want")
        self.target_n = Gauge("mot_optimizer_target_replicas", "Replicas the rules want")
        self.applied_res = Gauge("mot_optimizer_applied_resolution", "Resolution after the last action")
        self.applied_n = Gauge("mot_optimizer_applied_replicas", "Replicas after the last action")
        self.reconfigs = Counter("mot_optimizer_reconfigurations_total", "Applied changes", ["kind"])
        start_http_server(int(port))


def run(args):
    from m3 import cluster
    from m3 import planner
    caps, table = load_capacity(args.capacity)
    poisson = None if args.linear_capacity else planner.load()
    room = cluster.detector_room()
    choice = choose_1280_cores(caps, args.budget, room, poisson)
    cores1280, max1280, reach1280 = choice if choice else (2, 0, 0.0)
    cap = capacity_fn(caps, poisson, cores1280)
    policy = Policy(cap, cores1280, args.budget, args.headroom, args.down_intervals, max1280=max1280)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "optimizer_log.jsonl"
    exporter = Exporter(args.metrics_port)
    prom = cluster.prometheus_url()
    header = {"event": "start", "t_wall": time.time(), "interval_s": args.interval, "budget": args.budget,
              "headroom": args.headroom, "down_intervals": args.down_intervals,
              "capacity_source": "Poisson planner (m3.planner)" if poisson else "linear T2 per-replica",
              "capacity_640": {n: round(cap("640", n), 2) for n in range(1, args.budget + 1)},
              "capacity_1280": {n: round(cap("1280", n), 2) for n in range(1, args.budget // cores1280 + 1)},
              "cores1280": cores1280,
              "detector_room_cores": round(room, 2), "max_1280_replicas": max1280,
              "max_rate_1280": reach1280, "capacity_measured_on": table.get("measured_on"),
              "prometheus": prom}
    print(json.dumps(header), flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *a: stop.set())
    signal.signal(signal.SIGINT, lambda *a: stop.set())

    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(header) + "\n")
        log.flush()
        state = cluster.read_state()
        if abs(state["cores"]["1280"] - cores1280) > 1e-9:
            print(f"setting detect-1280 to {cores1280} cores per replica", flush=True)
            cluster.prepare_initial(*policy.decide(0.0), cores_1280=cores1280)
        started = time.time()
        window_s = parse_seconds(args.window)
        while not stop.is_set():
            tick = time.time()
            t0 = trace_start(run_dir)
            if t0 is None or tick < t0:
                print(f"[{tick - started:7.1f}s] trace not started; keeping the configuration", flush=True)
                log.write(json.dumps({"event": "no_data", "t_wall": tick, "t_s": round(tick - started, 2),
                                      "reason": "trace not started"}) + "\n")
                log.flush()
                stop.wait(max(0.0, args.interval - (time.time() - tick)))
                continue
            # only look back to the start of this run
            lookback = max(15, min(window_s, int(tick - t0)))
            q = dict(rate=args.rate_window, window=f"{lookback}s", step=args.step)
            try:
                observed = cluster.prom_query(prom, RATE_QUERY.format(**q))
                mean = cluster.prom_query(prom, MEAN_QUERY.format(**q)) or 0.0
            except Exception as error:
                print(f"prometheus query failed: {error}; keeping the configuration", flush=True)
                stop.wait(args.interval)
                continue
            if observed is None:
                print(f"[{tick - started:7.1f}s] no offered-rate data yet; keeping the configuration", flush=True)
                log.write(json.dumps({"event": "no_data", "t_wall": tick, "t_s": round(tick - started, 2)}) + "\n")
                log.flush()
                stop.wait(max(0.0, args.interval - (time.time() - tick)))
                continue
            state = cluster.read_state()
            current = (state["active"], state["replicas"][state["active"]])
            predicted, desired, action, reason = policy.step(observed, current)
            entry = {"event": "interval", "t_wall": tick, "t_s": round(tick - started, 2),
                     "observed_max_fps": round(observed, 3), "mean_fps": round(mean, 3),
                     "predicted_fps": round(predicted, 3), "current": list(current),
                     "desired": list(desired), "reason": reason}
            exporter.observed.set(observed)
            exporter.mean.set(mean)
            exporter.predicted.set(predicted)
            exporter.target_res.set(float(desired[0]))
            exporter.target_n.set(desired[1])
            if action is not None:
                try:
                    event = cluster.apply_config(*action, log=lambda m: print(m, flush=True))
                except Exception as error:  # try again next interval
                    event = {"kind": "error", "error": str(error)[:300], "t_done": time.time()}
                    print(f"  apply failed: {error}", flush=True)
                entry["action"] = list(action)
                entry["apply"] = event
                if event.get("kind") not in ("none", "error", "switch_failed"):
                    exporter.reconfigs.labels(kind=event["kind"]).inc()
                    current = tuple(action)
                else:
                    state = cluster.read_state()
                    current = (state["active"], state["replicas"][state["active"]])
            exporter.applied_res.set(float(current[0]))
            exporter.applied_n.set(current[1])
            print(f"[{entry['t_s']:7.1f}s] max {observed:5.1f} fps -> predict {predicted:5.1f} -> "
                  f"want {desired[0]} x{desired[1]} | {reason}"
                  + (f" | APPLIED {action[0]} x{action[1]}" if action else ""), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            if args.duration and time.time() - started >= args.duration:
                break
            stop.wait(max(0.0, args.interval - (time.time() - tick)))
        log.write(json.dumps({"event": "stop", "t_wall": time.time()}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--capacity", default=str(CAPACITY))
    parser.add_argument("--interval", type=float, default=15.0, help="seconds between decisions (15-30)")
    parser.add_argument("--budget", type=int, default=12, help="detector core budget")
    parser.add_argument("--headroom", type=float, default=1.2)
    parser.add_argument("--down-intervals", type=int, default=2,
                        help="intervals a lower rate must last before scaling down / back to 1280")
    parser.add_argument("--rate-window", default="15s")
    parser.add_argument("--window", default="1m")
    parser.add_argument("--step", default="5s")
    parser.add_argument("--metrics-port", type=int, default=9103)
    parser.add_argument("--linear-capacity", action="store_true",
                        help="ignore the Poisson planner table; use n x the T2 per-replica capacity")
    parser.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = until killed)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
