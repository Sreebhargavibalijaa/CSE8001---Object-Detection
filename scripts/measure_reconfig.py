"""T1: scale detect-640 from 1 to 3 replicas while frames are sent, then switch
640 -> 1280 -> 640 without stopping the service. Repeats 5 times and measures how
long a new pod takes to serve its first frame.

    python scripts/measure_reconfig.py      # -> docs/profile/reconfig.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from services import mot_pb2  # noqa: E402
from services.lib.detect_router import DetectRouter, ready_pods  # noqa: E402


def kubectl(namespace, *args):
    return subprocess.check_output(["kubectl", "-n", namespace, *args], text=True)


def k8s_scale(namespace, resolution, replicas):
    kubectl(namespace, "scale", f"deployment/detect-{resolution}", f"--replicas={replicas}")


def k8s_wait(namespace, resolution, replicas, timeout=900):
    if replicas <= 0:
        return
    kubectl(namespace, "rollout", "status", f"deployment/detect-{resolution}", f"--timeout={timeout}s")


def k8s_redirect(namespace, resolution):
    patch = json.dumps({"data": {"resolution": str(resolution)}})
    kubectl(namespace, "patch", "cm", "detect-active", "--type", "merge", "-p", patch)


def k8s_wait_endpoints(namespace, resolution, replicas, timeout=120):
    """Wait until the router can see the new pods."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if len(ready_pods(namespace, resolution)) >= replicas:
            return
        time.sleep(0.05)
    raise TimeoutError(f"detect-{resolution}: {replicas} ready endpoints not seen in {timeout}s")


def k8s_wait_gone(namespace, resolution, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = kubectl(namespace, "get", "pods", "-l", f"stage=detect,resolution={resolution}", "-o", "name")
        if not out.strip():
            return
        time.sleep(1)
    raise TimeoutError(f"detect-{resolution} pods still present after {timeout}s")


def node_info():
    try:
        nodes = json.loads(subprocess.check_output(["kubectl", "get", "nodes", "-o", "json"], text=True))
        item = nodes["items"][0]
        return f"k3s node {item['metadata']['name']} ({item['status']['capacity']['cpu']} vCPU), CPU only"
    except Exception:
        return "unknown"


def mot17_requests(frames_per_sequence=40, count=120):
    """Real test-slice frames (02, 04, 09), reused in a loop."""
    from profiling.k8s_profile import LoadPool
    pool = LoadPool(frames_per_sequence)
    frames = [pool.frame(item, item.stream_id) for item in pool.take(count)]

    def make(frame_id):
        return mot_pb2.DetectRequest(frames=[frames[frame_id % len(frames)]])

    return make


def stats(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return {"n": len(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


class Timeline:
    """Per-pod frame counts every few seconds, plus events."""

    def __init__(self, router, t0, every=0.5):
        self.router = router
        self.t0 = t0
        self.every = every
        self.samples = []
        self.events = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="timeline", daemon=True)

    def start(self):
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=5)

    def rel(self, t):
        return round(t - self.t0, 3)

    def mark(self, event, **extra):
        self.events.append({"t_s": self.rel(time.perf_counter()), "event": event, **extra})

    def _run(self):
        while not self.stop.is_set():
            self.samples.append({"t_s": self.rel(time.perf_counter()),
                                 "counts": self.router.snapshot()[0]})
            self.stop.wait(self.every)


class Sender:
    """Sends one frame at a time, so every frame is either served or an error."""

    def __init__(self, router, interval, make_request, timeout=5):
        self.router = router
        self.interval = interval
        self.make_request = make_request
        self.timeout = timeout
        self.stop = threading.Event()
        self.errors = []
        self.error_at = []
        self.sent = 0
        self.done_at = []
        self.thread = threading.Thread(target=self._run, name="frames", daemon=True)

    def longest_gap(self, start, end):
        """Longest wait between two served frames in [start, end]."""
        times = [start] + [t for t in self.done_at if start <= t <= end] + [end]
        return max(b - a for a, b in zip(times, times[1:]))

    def served_between(self, start, end):
        return sum(1 for t in self.done_at if start <= t <= end)

    def start(self):
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=5)

    def _run(self):
        frame_id = 0
        while not self.stop.is_set():
            request = self.make_request(frame_id)
            try:
                self.router.detect(request, timeout=self.timeout)
                self.sent += 1
                self.done_at.append(time.perf_counter())
            except Exception as error:
                self.errors.append(f"{time.strftime('%H:%M:%S')} {error}")
                self.error_at.append(time.perf_counter())
            frame_id += 1
            if self.interval:
                time.sleep(self.interval)


def print_counts(title, counts):
    print(title)
    print(f"  {'pod':<22} {'frames':>8}")
    for name in sorted(counts):
        print(f"  {name:<22} {counts[name]:>8}")
    if not counts:
        print("  (none)")


def switch(router, scale_up, wait_ready, redirect, scale_down, old, new):
    """Scale up, wait until ready, redirect, scale down; time the first frame."""
    before = set(router.snapshot()[0])
    t0 = time.perf_counter()
    scale_up()
    wait_ready()
    ready_s = time.perf_counter() - t0
    redirect()
    deadline = time.perf_counter() + 30
    served = None
    while time.perf_counter() < deadline:
        counts, first = router.snapshot()
        fresh = [name for name in counts
                 if name not in before and name.startswith(f"detect-{new}")]
        if fresh:
            served = min(fresh, key=lambda name: first[name])
            break
        time.sleep(0.005)
    if served is None:
        raise TimeoutError(f"detect-{new} never served a frame")
    first_s = router.snapshot()[1][served] - t0
    scale_down()
    return {"pod": served, "ready_s": ready_s, "first_frame_s": first_s,
            "after_ready_s": first_s - ready_s}


def wait_new_pods(router, before, prefix, count, timeout=120):
    """Names of `count` new pods that have served at least one frame."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        fresh = sorted(name for name in router.snapshot()[0]
                       if name.startswith(prefix) and name not in before)
        if len(fresh) >= count:
            return fresh
        time.sleep(0.01)
    raise TimeoutError(f"only {len(fresh)} new {prefix} pods served frames in {timeout}s")


def k8s_switch(router, sender, namespace, old, new, replicas):
    """Switch resolution with kubectl and the router."""
    start = time.perf_counter()
    result = switch(
        router,
        scale_up=lambda: k8s_scale(namespace, new, replicas),
        wait_ready=lambda: (k8s_wait(namespace, new, replicas),
                            k8s_wait_endpoints(namespace, new, replicas)),
        redirect=lambda: (k8s_redirect(namespace, new), router.set_active(new)),
        scale_down=lambda: k8s_scale(namespace, old, 0),
        old=old,
        new=new,
    )
    end = time.perf_counter()
    result["longest_gap_ms"] = sender.longest_gap(start, end) * 1000
    result["frames_served_during_switch"] = sender.served_between(start, end)
    print(f"  switch {old} -> {new}: new pod {result['pod']} Ready after {result['ready_s']:.1f} s, "
          f"first frame after {result['first_frame_s']:.1f} s; "
          f"{result['frames_served_during_switch']} frames served during the switch, "
          f"longest wait between frames {result['longest_gap_ms']:.0f} ms")
    return result


def run_k8s(args):
    ns = args.namespace
    errors_before = 0
    print("loading test-slice frames ...", flush=True)
    make_request = mot17_requests()

    # start: one 640 replica, no 1280 replicas
    k8s_scale(ns, "640", 1)
    k8s_wait(ns, "640", 1)
    k8s_scale(ns, "1280", 0)
    k8s_redirect(ns, "640")
    k8s_wait_gone(ns, "1280")
    k8s_wait_endpoints(ns, "640", 1)

    router = DetectRouter.from_cluster(ns, refresh_s=0.1)
    router.set_active("640")
    t_run = time.perf_counter()
    timeline = Timeline(router, t_run)
    timeline.start()
    sender = Sender(router, args.interval, make_request, timeout=args.timeout)
    sender.start()
    time.sleep(args.warmup)

    repeats = []
    for rep in range(1, args.repeats + 1):
        print(f"\n=== repeat {rep}/{args.repeats}", flush=True)

        # T1.2: scale detect-640 from 1 to 3 while frames are sent
        before = router.snapshot()[0]
        t0 = time.perf_counter()
        timeline.mark("scale detect-640 1->3", rep=rep)
        k8s_scale(ns, "640", 3)
        k8s_wait(ns, "640", 3)
        ready_s = time.perf_counter() - t0
        new_pods = wait_new_pods(router, before, "detect-640", 2)
        first = router.snapshot()[1]
        first_frame_s = {pod: first[pod] - t0 for pod in new_pods}
        time.sleep(args.hold)
        after = router.snapshot()[0]
        window = {pod: after[pod] - before.get(pod, 0) for pod in after
                  if pod.startswith("detect-640") and after[pod] - before.get(pod, 0) > 0}
        timeline.mark("detect-640 at 3 replicas", rep=rep)
        print_counts(f"detect-640 scaled 1 -> 3 mid-run: frames per pod from the scale call "
                     f"to {args.hold:.0f} s after the new pods were Ready", window)
        for pod in new_pods:
            print(f"  new pod {pod}: first frame {first_frame_s[pod]:.1f} s after the scale call")
        if len(window) < 3:
            raise SystemExit(f"expected 3 detect-640 pods to serve frames, saw {sorted(window)}")

        # T1.3: switch 640 -> 1280 and back
        timeline.mark("switch 640->1280 start", rep=rep)
        up = k8s_switch(router, sender, ns, "640", "1280", 1)
        timeline.mark("switch 640->1280 done", rep=rep)
        time.sleep(args.hold)
        timeline.mark("switch 1280->640 start", rep=rep)
        down = k8s_switch(router, sender, ns, "1280", "640", 1)
        timeline.mark("switch 1280->640 done", rep=rep)
        k8s_wait_gone(ns, "1280")
        time.sleep(args.hold)

        new_errors = sender.errors[errors_before:]
        errors_before = len(sender.errors)
        repeats.append({
            "repeat": rep,
            "scale_out": {"ready_s": ready_s, "new_pods": new_pods,
                          "first_frame_s": first_frame_s, "frames_per_pod": window},
            "switch_640_to_1280": up,
            "switch_1280_to_640": down,
            "errors": len(new_errors),
        })
        if new_errors:
            print(f"  ERRORS in this repeat: {new_errors[:3]}")

    sender.finish()
    timeline.finish()
    router.close()

    summary = {
        "scale_out_new_pod_first_frame_s": stats(
            [v for r in repeats for v in r["scale_out"]["first_frame_s"].values()]),
        "scale_out_ready_s": stats([r["scale_out"]["ready_s"] for r in repeats]),
        "switch_640_to_1280_first_frame_s": stats([r["switch_640_to_1280"]["first_frame_s"] for r in repeats]),
        "switch_640_to_1280_ready_s": stats([r["switch_640_to_1280"]["ready_s"] for r in repeats]),
        "switch_1280_to_640_first_frame_s": stats([r["switch_1280_to_640"]["first_frame_s"] for r in repeats]),
        "switch_1280_to_640_ready_s": stats([r["switch_1280_to_640"]["ready_s"] for r in repeats]),
        "longest_gap_during_switch_ms": max(
            max(r["switch_640_to_1280"]["longest_gap_ms"], r["switch_1280_to_640"]["longest_gap_ms"])
            for r in repeats),
    }
    out = {
        "mode": "k8s",
        "measured_on": node_info(),
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "definition": ("reconfiguration time = from the kubectl scale call until a new pod "
                       "has served its first frame (router-side timestamp)"),
        "sender": f"one frame in flight at a time, real MOT17 test-slice JPEGs, timeout {args.timeout:.0f} s",
        "repeats": repeats,
        "summary": summary,
        "frames_served": sender.sent,
        "errors": len(sender.errors),
        "first_errors": sender.errors[:5],
        "error_times_s": [timeline.rel(t) for t in sender.error_at],
        "timeline": {"every_s": timeline.every, "events": timeline.events, "samples": timeline.samples},
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== summary (seconds: median [min - max] over all repeats)")
    for key, value in summary.items():
        if isinstance(value, dict):
            print(f"  {key:<36} {value['median']:6.1f}  [{value['min']:.1f} - {value['max']:.1f}]  n={value['n']}")
        else:
            print(f"  {key:<36} {value:6.0f}")
    print(f"  frames served {sender.sent}, errors {len(sender.errors)}")
    for t_err in sender.error_at:
        rel = timeline.rel(t_err)
        before = [e for e in timeline.events if e["t_s"] <= rel]
        where = f"after '{before[-1]['event']}' (repeat {before[-1].get('rep')})" if before else "before the first step"
        print(f"  error at t={rel:.1f} s, {where}")
    print(f"wrote {path}")
    if sender.errors:
        raise SystemExit(f"service errors during the run: {sender.errors[:3]}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", default="mot17")
    parser.add_argument("--interval", type=float, default=0.02, help="pause between frames, seconds")
    parser.add_argument("--warmup", type=float, default=5.0, help="seconds")
    parser.add_argument("--hold", type=float, default=5.0, help="seconds")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=30.0, help="per-frame timeout, seconds")
    parser.add_argument("--out", default=str(ROOT / "docs" / "profile" / "reconfig.json"))
    run_k8s(parser.parse_args())


if __name__ == "__main__":
    main()
