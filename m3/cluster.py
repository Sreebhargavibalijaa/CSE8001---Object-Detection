"""Kubernetes and Prometheus helpers used by the M3 scripts.

A resolution switch works like T1: scale the new Deployment up, wait until it is
ready, update the detect-active ConfigMap, then scale the old one to 0. If both do
not fit on the node at once, the switch is done in steps, and it is rolled back if
the new pods never become ready.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from services.lib.detect_router import ready_pods  # noqa: E402

NS = "mot17"
RESOLUTIONS = ("640", "1280")
_APIS = {}


def apis():
    if not _APIS:
        from kubernetes import client, config
        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()
        _APIS["core"] = client.CoreV1Api()
        _APIS["apps"] = client.AppsV1Api()
    return _APIS["core"], _APIS["apps"]


def parse_cpu(value):
    if value is None:
        return 0.0
    value = str(value)
    return float(value[:-1]) / 1000.0 if value.endswith("m") else float(value)


def deployment_name(resolution):
    return f"detect-{resolution}"


def read_state():
    """Active resolution, replicas, ready pods and cores of both Deployments."""
    core, apps = apis()
    cm = core.read_namespaced_config_map("detect-active", NS)
    state = {"active": str((cm.data or {}).get("resolution", "640")), "replicas": {}, "ready": {}, "cores": {}}
    for res in RESOLUTIONS:
        dep = apps.read_namespaced_deployment(deployment_name(res), NS)
        container = dep.spec.template.spec.containers[0]
        limits = (container.resources.limits or {}) if container.resources else {}
        state["replicas"][res] = int(dep.spec.replicas or 0)
        state["ready"][res] = int(dep.status.ready_replicas or 0)
        state["cores"][res] = parse_cpu(limits.get("cpu"))
    return state


def node_cpu():
    """(allocatable cores, cores used by other pods, cores used by detector pods)."""
    core, _ = apis()
    nodes = core.list_node().items
    allocatable = sum(parse_cpu(n.status.allocatable.get("cpu")) for n in nodes)
    other = detectors = 0.0
    for pod in core.list_pod_for_all_namespaces().items:
        if not pod.spec.node_name or pod.status.phase in ("Succeeded", "Failed"):
            continue
        cpu = sum(parse_cpu(((c.resources.requests or {}) if c.resources else {}).get("cpu"))
                  for c in pod.spec.containers)
        if pod.metadata.namespace == NS and (pod.metadata.labels or {}).get("stage") == "detect":
            detectors += cpu
        else:
            other += cpu
    return allocatable, other, detectors


def detector_room():
    """Cores left for detector pods on the node."""
    allocatable, other, _ = node_cpu()
    return allocatable - other


def free_cpu():
    allocatable, other, detectors = node_cpu()
    return allocatable - other - detectors


def scale(resolution, replicas):
    _, apps = apis()
    apps.patch_namespaced_deployment_scale(deployment_name(resolution), NS, {"spec": {"replicas": int(replicas)}})


def wait_ready(resolution, replicas, timeout=300.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if len(ready_pods(NS, resolution)) >= replicas:
            return
        time.sleep(0.2)
    raise TimeoutError(f"detect-{resolution}: {replicas} ready pods not seen in {timeout:.0f} s")


def wait_gone(resolution, timeout=120.0):
    core, _ = apis()
    deadline = time.time() + timeout
    while time.time() < deadline:
        pods = core.list_namespaced_pod(NS, label_selector=f"stage=detect,resolution={resolution}").items
        if not pods:
            return
        time.sleep(0.5)


def set_active(resolution):
    core, _ = apis()
    core.patch_namespaced_config_map("detect-active", NS, {"data": {"resolution": str(resolution)}})


def set_cores(resolution, cores):
    """Set CPU per replica and thread counts. Only call it with 0 replicas."""
    _, apps = apis()
    if abs(read_state()["cores"][resolution] - cores) < 1e-9:
        return False
    cpu = str(int(cores))
    patch = {"spec": {"template": {"spec": {"containers": [{
        "name": "detect",
        "env": [{"name": n, "value": cpu} for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")],
        "resources": {"requests": {"cpu": cpu}, "limits": {"cpu": cpu}},
    }]}}}}
    apps.patch_namespaced_deployment(deployment_name(resolution), NS, patch)
    return True


def apply_config(resolution, replicas, drain_s=1.0, log=print):
    """Move the detector stage to (resolution, replicas). Returns an event dict."""
    resolution, replicas = str(resolution), int(replicas)
    state = read_state()
    event = {"t_start": time.time(), "from": [state["active"], state["replicas"][state["active"]]],
             "to": [resolution, replicas]}
    if state["active"] == resolution:
        if state["replicas"][resolution] == replicas:
            event["kind"] = "none"
            return event
        scale(resolution, replicas)
        event["kind"] = "scale_up" if replicas > state["replicas"][resolution] else "scale_down"
        event["t_done"] = time.time()
        log(f"  scale detect-{resolution}: {state['replicas'][resolution]} -> {replicas}")
        return event
    old = state["active"]
    cores_new = state["cores"][resolution] or 1.0
    current_new = len(ready_pods(NS, resolution))
    fits = int((free_cpu() + current_new * cores_new + 1e-6) // cores_new)
    first = max(1, min(replicas, fits))
    if first == 0 or fits < 1:
        first = 1
    if first < replicas:
        log(f"  switch detect-{old} -> detect-{resolution} x{replicas}: only {first} fit next to "
            f"detect-{old}; staged switch")
    else:
        log(f"  switch detect-{old} -> detect-{resolution} x{replicas}: scaling up")
    if fits < 1:
        # not even one new replica fits: free some cores first
        old_n = state["replicas"][old]
        drop = max(1, int(-(-(cores_new - max(0.0, free_cpu())) // max(state["cores"][old], 0.001))))
        log(f"  making room: detect-{old} {old_n} -> {max(1, old_n - drop)}")
        scale(old, max(1, old_n - drop))
        time.sleep(5)
    scale(resolution, first)
    try:
        wait_ready(resolution, first, timeout=180)
    except TimeoutError:
        scale(resolution, 0)
        event.update({"kind": "switch_failed", "t_done": time.time()})
        log(f"  switch FAILED: detect-{resolution} not Ready in 180 s; rolled back, staying on detect-{old}")
        return event
    event["t_ready"] = time.time()
    set_active(resolution)
    event["t_redirect"] = time.time()
    time.sleep(drain_s)
    scale(old, 0)
    if first < replicas:
        wait_gone(old)
        scale(resolution, replicas)
        event["staged_first"] = first
    event["t_done"] = time.time()
    event["kind"] = "switch"
    log(f"  switch done: Ready after {event['t_ready'] - event['t_start']:.1f} s, old scaled to 0"
        + (f", then {first} -> {replicas} replicas" if first < replicas else ""))
    return event


def prepare_initial(resolution, replicas, cores_1280=None, log=print):
    """Start a run from a clean state with only (resolution, replicas) running."""
    resolution, replicas = str(resolution), int(replicas)
    other = "640" if resolution == "1280" else "1280"
    if cores_1280 is not None and abs(read_state()["cores"]["1280"] - cores_1280) > 1e-9:
        if read_state()["active"] == "1280":
            apply_config("640", 1, log=log)
        scale("1280", 0)
        wait_gone("1280")
        set_cores("1280", cores_1280)
        log(f"  detect-1280 set to {cores_1280:g} cores per replica")
    event = apply_config(resolution, replicas, log=log)
    wait_ready(resolution, replicas)
    scale(other, 0)
    wait_gone(other)
    return event


def prometheus_url():
    core, _ = apis()
    svc = core.read_namespaced_service("prometheus", NS)
    return f"http://{svc.spec.cluster_ip}:9090"


def prom_query(url, query, timeout=5.0):
    """First value of a Prometheus query, or None."""
    import requests
    response = requests.get(f"{url}/api/v1/query", params={"query": query}, timeout=timeout)
    response.raise_for_status()
    result = response.json()["data"]["result"]
    if not result:
        return None
    value = float(result[0]["value"][1])
    return None if math.isnan(value) else value


def track_address(pod="track-0"):
    core, _ = apis()
    return f"{core.read_namespaced_pod(pod, NS).status.pod_ip}:50051"


def pods_snapshot():
    """Detector and tracker pods that exist right now."""
    core, _ = apis()
    out = []
    for pod in core.list_namespaced_pod(NS, label_selector="stage in (detect,track)").items:
        if pod.status.phase in ("Succeeded", "Failed"):
            continue
        container = pod.spec.containers[0]
        limits = (container.resources.limits or {}) if container.resources else {}
        ready = any(c.type == "Ready" and c.status == "True" for c in (pod.status.conditions or []))
        out.append({
            "name": pod.metadata.name,
            "stage": (pod.metadata.labels or {}).get("stage"),
            "resolution": (pod.metadata.labels or {}).get("resolution"),
            "cores": parse_cpu(limits.get("cpu")),
            "ready": ready,
            "terminating": pod.metadata.deletion_timestamp is not None,
        })
    return out


def active_resolution():
    core, _ = apis()
    return str((core.read_namespaced_config_map("detect-active", NS).data or {}).get("resolution", "640"))
