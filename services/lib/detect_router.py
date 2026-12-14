"""Frame router for stateless detectors.

Each resolution is its own Deployment (detect-640, detect-1280). Frames go
only to ready pods of the active one, round-robin. The pod list is refreshed
so a replica added mid-run receives traffic. Switching resolution does not
stop the service: scale the new Deployment up, wait until it is ready,
then point this router at it, then scale the old Deployment to zero.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time

import grpc

from services import mot_pb2_grpc


GRPC_OPTIONS = (
    ("grpc.max_send_message_length", 32 << 20),
    ("grpc.max_receive_message_length", 32 << 20),
)


class DetectRouter:
    def __init__(self, discover, active="640", refresh_s=0.2):
        self.discover = discover
        self.active = str(active)
        self.refresh_s = float(refresh_s)
        self.lock = threading.Lock()
        self.pods = []
        self.channels = {}
        self.stubs = {}
        self.rr = 0
        self.last_refresh = 0.0
        self.counts = {}
        self.first_served = {}
        self.stopped = False

    @classmethod
    def fixed(cls, address):
        """One address, no discovery. Used when DETECT_ADDR is set."""
        return cls(lambda _resolution: [("detect", address)], active="fixed", refresh_s=3600)

    @classmethod
    def from_cluster(cls, namespace=None, refresh_s=0.2):
        namespace = namespace or os.environ.get("DETECT_NAMESPACE", "mot17")
        router = cls(
            lambda resolution: ready_pods(namespace, resolution),
            active=active_resolution(namespace),
            refresh_s=refresh_s,
        )
        router.watch_active(lambda: active_resolution(namespace))
        return router

    def watch_active(self, read_active, interval=0.2):
        """Follow ConfigMap detect-active. Redirects only after the map changes."""

        def loop():
            while not self.stopped:
                try:
                    active = str(read_active() or "").strip()
                    if active:
                        self.set_active(active)
                except Exception:
                    pass
                time.sleep(interval)

        threading.Thread(target=loop, name="detect-active", daemon=True).start()

    def set_active(self, resolution):
        resolution = str(resolution)
        with self.lock:
            if resolution == self.active:
                return
            self.active = resolution
            self.pods = []
            self.rr = 0
            self.last_refresh = 0.0

    def close(self):
        self.stopped = True
        with self.lock:
            channels = list(self.channels.values())
            self.channels.clear()
            self.stubs.clear()
            self.pods = []
        for channel in channels:
            channel.close()

    def detect(self, request, timeout=120):
        stub, dialed = self._pick()
        response, call = stub.Detect.with_call(request, timeout=timeout)
        meta = dict(call.trailing_metadata() or ())
        name = meta.get("x-pod") or dialed
        now = time.perf_counter()
        with self.lock:
            self.counts[name] = self.counts.get(name, 0) + 1
            self.first_served.setdefault(name, now)
        return response

    def snapshot(self):
        with self.lock:
            return dict(self.counts), dict(self.first_served)

    def _pick(self):
        active = self._refresh()
        with self.lock:
            if not self.pods or self.active != active:
                raise RuntimeError(f"no ready pods for detect-{active}")
            name, address = self.pods[self.rr % len(self.pods)]
            self.rr += 1
            stub = self.stubs.get(address)
            if stub is None:
                channel = grpc.insecure_channel(address, options=GRPC_OPTIONS)
                self.channels[address] = channel
                stub = mot_pb2_grpc.DetectorStub(channel)
                self.stubs[address] = stub
            return stub, name

    def _refresh(self):
        with self.lock:
            active = self.active
            fresh = (not self.pods) or (time.monotonic() - self.last_refresh) >= self.refresh_s
        if not fresh:
            return active
        found = list(self.discover(active))
        with self.lock:
            if self.active != active:
                return self.active
            self.last_refresh = time.monotonic()
            old = {address for _, address in self.pods}
            new = {address for _, address in found}
            for address in old - new:
                channel = self.channels.pop(address, None)
                self.stubs.pop(address, None)
                if channel is not None:
                    channel.close()
            self.pods = found
        return active


def active_resolution(namespace, default="640"):
    try:
        out = subprocess.check_output(
            ["kubectl", "-n", namespace, "get", "cm", "detect-active",
             "-o", "jsonpath={.data.resolution}"],
            text=True, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return default
    return out.strip() or default


def ready_pods(namespace, resolution, port=50051):
    """Ready endpoints of the headless detect-<resolution> Service."""
    out = subprocess.check_output(
        ["kubectl", "-n", namespace, "get", "endpoints", f"detect-{resolution}", "-o", "json"],
        text=True, stderr=subprocess.DEVNULL)
    data = json.loads(out or "{}")
    pods = []
    for subset in data.get("subsets") or []:
        for addr in subset.get("addresses") or []:
            ref = addr.get("targetRef") or {}
            name = ref.get("name") or addr.get("ip")
            pods.append((name, f"{addr['ip']}:{port}"))
    pods.sort()
    return pods
