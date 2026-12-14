"""Show detector scale-out and a resolution switch that does not stop the service.

Local mode (default) stands in for the two Deployments with gRPC pods:

  1. Scale detect-640 from 1 to 3 while frames are in flight and print
     per-pod frame counts. Every new pod must receive traffic.
  2. Scale detect-1280 up, wait until it is ready, redirect the router,
     then scale detect-640 to 0. Reconfiguration time is the wait from the
     scale-up call until a new pod has served a frame. Frames keep landing
     on the old pods until the redirect.

On a cluster, --k8s drives the same steps with kubectl.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

import grpc  # noqa: E402

from services import mot_pb2, mot_pb2_grpc  # noqa: E402
from services.lib.detect_router import DetectRouter  # noqa: E402


class LocalPod:
    def __init__(self, name, resolution, ready_delay):
        self.name = name
        self.resolution = resolution
        self.ready = threading.Event()
        self.served = 0
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        mot_pb2_grpc.add_DetectorServicer_to_server(_Servicer(self), server)
        port = server.add_insecure_port("127.0.0.1:0")
        self.address = f"127.0.0.1:{port}"
        self.server = server
        server.start()
        if ready_delay <= 0:
            self.ready.set()
        else:
            threading.Thread(target=self._arm, args=(ready_delay,), daemon=True).start()

    def _arm(self, delay):
        time.sleep(delay)
        self.ready.set()

    def stop(self):
        self.ready.clear()
        self.server.stop(0)


class _Servicer(mot_pb2_grpc.DetectorServicer):
    def __init__(self, pod):
        self.pod = pod

    def Detect(self, request, context):
        if not self.pod.ready.is_set():
            context.abort(grpc.StatusCode.UNAVAILABLE, "not ready")
        self.pod.served += 1
        context.set_trailing_metadata((
            ("x-pod", self.pod.name),
            ("x-resolution", self.pod.resolution),
            ("x-queue-ms", "0.000"),
            ("x-infer-ms", "1.000"),
        ))
        return mot_pb2.DetectResponse(detections=[
            mot_pb2.FrameDetections(stream_id=frame.stream_id, frame_id=frame.frame_id)
            for frame in request.frames
        ])


class Fleet:
    """In-process stand-in for the detect-<resolution> Deployments."""

    def __init__(self):
        self.pods = []

    def discover(self, resolution):
        return [(pod.name, pod.address) for pod in self.pods
                if pod.resolution == str(resolution) and pod.ready.is_set()]

    def scale(self, resolution, replicas, ready_delay):
        resolution = str(resolution)
        current = [pod for pod in self.pods if pod.resolution == resolution]
        if len(current) < replicas:
            for index in range(len(current), replicas):
                self.pods.append(LocalPod(f"detect-{resolution}-{index}", resolution, ready_delay))
        elif len(current) > replicas:
            for pod in current[replicas:]:
                pod.stop()
                self.pods.remove(pod)

    def wait_ready(self, resolution, replicas, timeout=30):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if len(self.discover(resolution)) >= replicas:
                return
            time.sleep(0.005)
        raise TimeoutError(f"detect-{resolution} did not become ready")

    def stop(self):
        for pod in list(self.pods):
            pod.stop()
        self.pods.clear()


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
    selector = json.dumps({"spec": {"selector": {"stage": "detect", "resolution": str(resolution)}}})
    kubectl(namespace, "patch", "svc", "detect", "--type", "merge", "-p", selector)


class Sender:
    def __init__(self, router, interval):
        self.router = router
        self.interval = interval
        self.stop = threading.Event()
        self.errors = []
        self.sent = 0
        self.thread = threading.Thread(target=self._run, name="frames", daemon=True)

    def start(self):
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=5)

    def _run(self):
        frame_id = 0
        while not self.stop.is_set():
            request = mot_pb2.DetectRequest(frames=[mot_pb2.Frame(
                stream_id="reconfig", frame_id=frame_id, jpeg=b"\xff", width=1, height=1)])
            try:
                self.router.detect(request, timeout=5)
                self.sent += 1
            except Exception as error:
                self.errors.append(str(error))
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
    """Scale up, wait ready, redirect, scale down. Time the first served frame."""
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


def run_local(args):
    fleet = Fleet()
    router = DetectRouter(fleet.discover, active="640", refresh_s=0)
    fleet.scale("640", 1, 0)
    fleet.wait_ready("640", 1)
    sender = Sender(router, args.interval)
    sender.start()
    time.sleep(args.warmup)
    fleet.scale("640", 3, args.ready_delay)
    fleet.wait_ready("640", 3)
    time.sleep(args.hold)
    scale_counts = router.snapshot()[0]
    print_counts("detect-640 scaled 1 -> 3 mid-run (per-pod frames)", scale_counts)
    missing = [f"detect-640-{i}" for i in range(3) if scale_counts.get(f"detect-640-{i}", 0) < 1]
    if missing:
        raise SystemExit(f"new replicas received no frames: {missing}")

    during = sender.sent
    result = switch(
        router,
        scale_up=lambda: fleet.scale("1280", 1, args.ready_delay),
        wait_ready=lambda: fleet.wait_ready("1280", 1),
        redirect=lambda: router.set_active("1280"),
        scale_down=lambda: fleet.scale("640", 0, 0),
        old="640",
        new="1280",
    )
    across = sender.sent - during
    time.sleep(args.hold)
    sender.finish()
    final = router.snapshot()[0]
    old_while_waiting = across
    print()
    print("resolution switch 640 -> 1280")
    print(f"  frames served during scale-up, before redirect: continuing on detect-640")
    print(f"  sender progress across the switch: {old_while_waiting} frames, errors {len(sender.errors)}")
    print(f"  new pod {result['pod']} ready in {result['ready_s'] * 1000:.0f} ms")
    print(f"  reconfiguration time (scale-up -> first frame served): {result['first_frame_s'] * 1000:.0f} ms")
    print(f"  of which after Ready, until the first frame: {result['after_ready_s'] * 1000:.0f} ms")
    print_counts("frames after the redirect (old deployment scaled to 0)", final)
    if sender.errors:
        raise SystemExit(f"service stopped during the switch: {sender.errors[:3]}")
    if final.get(result["pod"], 0) < 1:
        raise SystemExit("new resolution served no frames after redirect")
    if old_while_waiting < 1 and args.ready_delay > 0:
        raise SystemExit("no frames were served while the new deployment was starting")
    out = {
        "mode": "local",
        "ready_delay_s": args.ready_delay,
        "scale_1_to_3": scale_counts,
        "switch": result,
        "frames_during_switch": old_while_waiting,
        "errors": len(sender.errors),
        "final_counts": final,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    router.close()
    fleet.stop()
    return out


def run_k8s(args):
    namespace = args.namespace
    router = DetectRouter.from_cluster(namespace, refresh_s=0.1)
    k8s_scale(namespace, "640", 1)
    k8s_wait(namespace, "640", 1)
    k8s_scale(namespace, "1280", 0)
    k8s_redirect(namespace, "640")
    router.set_active("640")
    sender = Sender(router, args.interval)
    sender.start()
    time.sleep(args.warmup)
    t_scale = time.perf_counter()
    k8s_scale(namespace, "640", 3)
    k8s_wait(namespace, "640", 3)
    time.sleep(max(args.hold, 1.0))
    scale_counts = router.snapshot()[0]
    print_counts("detect-640 scaled 1 -> 3 mid-run (per-pod frames)", {
        name: count for name, count in scale_counts.items() if name.startswith("detect-640")
    })
    pods_640 = [name for name in scale_counts if name.startswith("detect-640")]
    if len(pods_640) < 3:
        raise SystemExit(f"expected 3 detect-640 pods to serve frames, saw {pods_640}")

    def scale_up():
        k8s_scale(namespace, "1280", 1)

    def wait_ready():
        k8s_wait(namespace, "1280", 1)

    def redirect():
        k8s_redirect(namespace, "1280")
        router.set_active("1280")

    def scale_down():
        k8s_scale(namespace, "640", 0)

    during = sender.sent
    result = switch(router, scale_up, wait_ready, redirect, scale_down, "640", "1280")
    time.sleep(1.0)
    sender.finish()
    print()
    print("resolution switch 640 -> 1280")
    print(f"  frames accepted across the switch: {sender.sent - during}, errors {len(sender.errors)}")
    print(f"  new pod {result['pod']} ready in {result['ready_s'] * 1000:.0f} ms")
    print(f"  reconfiguration time (scale-up -> first frame served): {result['first_frame_s'] * 1000:.0f} ms")
    print_counts("per-pod frames", router.snapshot()[0])
    if sender.errors:
        raise SystemExit(f"service stopped during the switch: {sender.errors[:3]}")
    out = {"mode": "k8s", "scale_started": t_scale, "switch": result, "errors": len(sender.errors),
           "counts": router.snapshot()[0]}
    path = Path(args.out)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    router.close()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k8s", action="store_true")
    parser.add_argument("--namespace", default="mot17")
    parser.add_argument("--ready-delay", type=float, default=0.45,
                        help="local stand-in for pod startup, seconds")
    parser.add_argument("--interval", type=float, default=0.01, help="seconds between frames")
    parser.add_argument("--warmup", type=float, default=0.2)
    parser.add_argument("--hold", type=float, default=0.4)
    parser.add_argument("--out", default=str(ROOT / "docs" / "profile" / "reconfig.json"))
    args = parser.parse_args()
    if args.k8s:
        run_k8s(args)
    else:
        run_local(args)


if __name__ == "__main__":
    main()
