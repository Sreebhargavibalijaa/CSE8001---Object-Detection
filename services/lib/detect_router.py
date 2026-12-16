"""Frame router for the detector pods.

detect-640 and detect-1280 are separate Deployments. The router sends each frame to
the ready pod of the active resolution (from the detect-active ConfigMap) with the
fewest frames in flight. It finds the pods through the Kubernetes API and refreshes
the list in the background, so new replicas get traffic.
"""

from __future__ import annotations

import os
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
        self.inflight = {}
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
        """Follow the detect-active ConfigMap and keep the pod list fresh."""

        last_seen = [None]

        def loop():
            while not self.stopped:
                try:
                    active = str(read_active() or "").strip()
                    # only act when the ConfigMap value changes
                    if active and active != last_seen[0]:
                        last_seen[0] = active
                        self.set_active(active)
                except Exception:
                    pass
                try:
                    self._refresh(force=True)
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
        return self.detect_with_pod(request, timeout)[0]

    def detect_with_pod(self, request, timeout=120):
        """Returns (response, pod name). Retries once if the pod is gone."""
        deadline = time.perf_counter() + timeout
        for attempt in (0, 1):
            stub, dialed, address = self._pick()
            try:
                response, call = stub.Detect.with_call(
                    request, timeout=max(0.001, deadline - time.perf_counter()))
                break
            except grpc.RpcError as error:
                if (attempt == 1 or error.code() != grpc.StatusCode.UNAVAILABLE
                        or deadline - time.perf_counter() <= 0):
                    raise
                with self.lock:
                    self.last_refresh = 0.0
            finally:
                with self.lock:
                    self.inflight[address] = max(0, self.inflight.get(address, 1) - 1)
        meta = dict(call.trailing_metadata() or ())
        name = meta.get("x-pod") or dialed
        now = time.perf_counter()
        with self.lock:
            self.counts[name] = self.counts.get(name, 0) + 1
            self.first_served.setdefault(name, now)
        return response, name

    def snapshot(self):
        with self.lock:
            return dict(self.counts), dict(self.first_served)

    def _pick(self):
        active = self._refresh()
        with self.lock:
            if not self.pods or self.active != active:
                raise RuntimeError(f"no ready pods for detect-{active}")
            count = len(self.pods)
            start = self.rr % count
            self.rr += 1
            order = [self.pods[(start + i) % count] for i in range(count)]
            name, address = min(order, key=lambda pod: self.inflight.get(pod[1], 0))
            self.inflight[address] = self.inflight.get(address, 0) + 1
            stub = self.stubs.get(address)
            if stub is None:
                channel = grpc.insecure_channel(address, options=GRPC_OPTIONS)
                self.channels[address] = channel
                stub = mot_pb2_grpc.DetectorStub(channel)
                self.stubs[address] = stub
            return stub, name, address

    def _refresh(self, force=False):
        for _ in range(3):
            with self.lock:
                active = self.active
                fresh = force or (not self.pods) or (time.monotonic() - self.last_refresh) >= self.refresh_s
            if not fresh:
                return active
            found = list(self.discover(active))
            with self.lock:
                if self.active != active:
                    # the resolution changed during this read: read the new one
                    force = True
                    continue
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
        with self.lock:
            return self.active


_APIS = {}
_API_LOCK = threading.Lock()


def _api(kind):
    """Kubernetes API clients (ServiceAccount in a pod, kubeconfig on the host)."""
    with _API_LOCK:
        if not _APIS:
            from kubernetes import client, config
            try:
                config.load_incluster_config()
            except config.ConfigException:
                config.load_kube_config()
            _APIS["core"] = client.CoreV1Api()
            _APIS["discovery"] = client.DiscoveryV1Api()
        return _APIS[kind]


def active_resolution(namespace, default="640"):
    """Resolution in the detect-active ConfigMap (the default if it does not exist)."""
    from kubernetes.client.rest import ApiException
    try:
        cm = _api("core").read_namespaced_config_map("detect-active", namespace)
    except ApiException as error:
        if error.status == 404:
            return default
        raise
    return str((cm.data or {}).get("resolution") or default).strip()


def ready_pods(namespace, resolution, port=50051):
    """Ready pods behind the detect-<resolution> Service."""
    slices = _api("discovery").list_namespaced_endpoint_slice(
        namespace, label_selector=f"kubernetes.io/service-name=detect-{resolution}")
    pods = set()
    for item in slices.items or []:
        for endpoint in item.endpoints or []:
            cond = endpoint.conditions
            ready = True if cond is None or cond.ready is None else bool(cond.ready)
            terminating = bool(cond is not None and cond.terminating)
            if not ready or terminating:
                continue
            ref = endpoint.target_ref
            for ip in endpoint.addresses or []:
                name = ref.name if ref is not None and ref.name else ip
                pods.add((name, f"{ip}:{port}"))
    return sorted(pods)
