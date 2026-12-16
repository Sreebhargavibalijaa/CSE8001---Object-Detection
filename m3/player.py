"""Plays a load trace through the pipeline: frame router -> detector -> tracker.

Frames are sent at their trace times (open loop). Streams 02, 04 and 09 take the
frames in turn, each in frame order. A frame that is not back within the deadline
(1 s) is a timeout: the tracker still gets it, with no boxes.

Writes runs/<name>/ (meta.json, frames.csv, timeline.csv, tracks/) and exports
metrics for Prometheus on port 9102.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "mot_pipeline (Object_Detection + Tracking)"
sys.path[:0] = [str(ROOT), str(PIPELINE)]

import grpc  # noqa: E402

from services import mot_pb2, mot_pb2_grpc  # noqa: E402

FRAME_FIELDS = ["idx", "stream", "root", "sequence", "replay", "frame_id", "t_sched", "t_det", "t_track",
                "latency_s", "status", "within_slo", "resolution", "pod", "boxes", "tracks",
                "shape_checked", "shape_passed"]
TIMELINE_FIELDS = ["t", "offered_fps", "served_fps", "p95_ms_10s", "active_resolution",
                   "ready_640", "ready_1280", "pods_640", "pods_1280", "detector_cores", "cores_in_use"]
LAT_BUCKETS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.324, 0.4, 0.5, 0.75, 1.0, 2.0)


class Metrics:
    def __init__(self, port, slo_s):
        from prometheus_client import Counter, Gauge, Histogram, start_http_server
        self.offered = Counter("mot_offered_frames_total", "Frames offered by the trace player")
        self.latency = Histogram("mot_e2e_latency_seconds", "End-to-end latency (send -> tracker answer)",
                                 buckets=LAT_BUCKETS)
        self.frames = Counter("mot_frames_total", "Frame outcomes", ["status"])
        self.resolution = Gauge("mot_cluster_active_resolution", "Resolution receiving frames (px)")
        self.replicas = Gauge("mot_cluster_detector_replicas", "Ready detector replicas", ["resolution"])
        self.cores = Gauge("mot_cluster_cores_in_use", "CPU cores held by detector and tracker pods")
        self.shape = Counter("mot_shape_assertion_total",
                             "Box-shape assertion on detector boxes (border-cut boxes exempt)", ["result"])
        self.slo = Gauge("mot_slo_seconds", "SLO: p95 end-to-end latency")
        self.slo.set(slo_s)
        start_http_server(int(port))


_METRICS = {}


def get_metrics(port, slo_s):
    """Create the Prometheus metrics once per process."""
    key = int(port)
    if key not in _METRICS:
        _METRICS[key] = Metrics(key, slo_s)
    _METRICS[key].slo.set(slo_s)
    return _METRICS[key]


class NullMetrics:
    def __getattr__(self, name):
        return self

    def __call__(self, *a, **k):
        return self

    def labels(self, *a, **k):
        return self


class Stream:
    """Gives the frames of one stream to the tracker in frame order."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next = 0
        self.ready = {}


class Player:
    def __init__(self, run_dir, arrivals, frames, router, track_stub, slo_s, deadline_s,
                 metrics=None, sampler=None, run_name=None, workers=512, shape_bounds=None):
        self.run_dir = Path(run_dir)
        self.arrivals = arrivals
        self.frames = frames          # (FrameReq, jpeg) per arrival
        self.router = router
        self.track = track_stub
        self.slo_s = slo_s
        self.deadline_s = deadline_s
        self.metrics = metrics or NullMetrics()
        self.sampler = sampler
        self.run_name = run_name or self.run_dir.name
        self.shape_bounds = shape_bounds
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.records = []
        self.streams = {}
        self.tracks = {}
        self.track_lock = threading.Lock()
        self.timeline = []
        self.done_lat = deque()       # for the rolling 10 s p95
        self.lat_lock = threading.Lock()
        self.stop = threading.Event()
        self.t0 = None

    # frames
    def _records(self):
        per_stream_seq = {}
        for idx, ((item, jpeg), t) in enumerate(zip(self.frames, self.arrivals)):
            stream = f"{self.run_name}/{item.stream_id}"
            seq = per_stream_seq.get(stream, 0)
            per_stream_seq[stream] = seq + 1
            self.streams.setdefault(stream, Stream())
            self.records.append({
                "idx": idx, "stream": stream, "root": getattr(item, "root", "test_slice"),
                "sequence": item.sequence, "replay": item.replay, "shape_checked": 0, "shape_passed": 0,
                "frame_id": item.frame_id, "seq": seq, "t_sched": t, "t_det": None, "t_track": None,
                "latency_s": None, "status": None, "within_slo": 0, "resolution": "", "pod": "",
                "boxes": 0, "tracks": 0, "width": item.width, "height": item.height, "jpeg": jpeg,
            })

    def now(self):
        return time.perf_counter() - self.t0

    def _send(self, rec):
        boxes = None
        try:
            remaining = self.deadline_s - (self.now() - rec["t_sched"])
            if remaining <= 0:
                rec["status"] = "timeout"
            else:
                request = mot_pb2.DetectRequest(frames=[mot_pb2.Frame(
                    stream_id=rec["stream"], frame_id=rec["frame_id"], jpeg=rec["jpeg"],
                    width=rec["width"], height=rec["height"])])
                response, pod = self.router.detect_with_pod(request, timeout=remaining)
                boxes = list(response.detections[0].boxes) if response.detections else []
                rec["pod"] = pod
                rec["resolution"] = "1280" if "1280" in pod else ("640" if "640" in pod else "")
                rec["status"] = "ok"
        except grpc.RpcError as error:
            rec["status"] = "timeout" if error.code() == grpc.StatusCode.DEADLINE_EXCEEDED else "error"
        except Exception:
            rec["status"] = "error"
        finally:
            rec["t_det"] = self.now()
            self._deliver(rec, boxes)

    def _deliver(self, rec, boxes):
        stream = self.streams[rec["stream"]]
        with stream.lock:
            stream.ready[rec["seq"]] = (rec, boxes)
            while stream.next in stream.ready:
                item, item_boxes = stream.ready.pop(stream.next)
                self._track(item, item_boxes or [])
                stream.next += 1

    def _track(self, rec, boxes):
        try:
            response = self.track.Track(mot_pb2.TrackRequest(
                stream_id=rec["stream"], frame_id=rec["frame_id"], width=rec["width"],
                height=rec["height"], boxes=boxes), timeout=30)
            rows = [(t.frame_id, t.track_id, t.left, t.top, t.width, t.height, t.confidence)
                    for t in response.tracks if t.frame_id == rec["frame_id"]]
            rec["tracks"] = len(rows)
            with self.track_lock:
                self.tracks.setdefault((rec["sequence"], rec["replay"]), []).extend(rows)
        except Exception:
            if rec["status"] == "ok":
                rec["status"] = "error"
        rec["t_track"] = self.now()
        rec["boxes"] = len(boxes)
        if self.shape_bounds is not None and boxes:
            from m3.shape import check
            checked, passed = check([(b.x1, b.y1, b.x2, b.y2) for b in boxes],
                                    rec["width"], rec["height"], self.shape_bounds)
            rec["shape_checked"], rec["shape_passed"] = checked, passed
            if passed:
                self.metrics.shape.labels(result="pass").inc(passed)
            if checked - passed:
                self.metrics.shape.labels(result="fail").inc(checked - passed)
        rec["jpeg"] = None
        if rec["status"] == "ok":
            rec["latency_s"] = rec["t_track"] - rec["t_sched"]
            rec["within_slo"] = int(rec["latency_s"] <= self.slo_s)
            self.metrics.latency.observe(rec["latency_s"])
            with self.lat_lock:
                self.done_lat.append((rec["t_track"], rec["latency_s"]))
            self.metrics.frames.labels(status="ok_within_slo" if rec["within_slo"] else "ok_late").inc()
        else:
            self.metrics.frames.labels(status=rec["status"]).inc()
            if rec["status"] == "timeout":
                # a timeout counts as the deadline in the rolling p95
                with self.lat_lock:
                    self.done_lat.append((rec["t_track"], self.deadline_s))

    # timeline
    def _sample_loop(self):
        offered_i = served_i = 0
        while not self.stop.wait(1.0):
            t = self.now()
            while offered_i < len(self.records) and self.records[offered_i]["t_sched"] <= t:
                offered_i += 1
            offered_1s = sum(1 for r in self.records[max(0, offered_i - 200):offered_i] if r["t_sched"] > t - 1)
            with self.lat_lock:
                while self.done_lat and self.done_lat[0][0] < t - 10:
                    self.done_lat.popleft()
                lats = sorted(lat for _, lat in self.done_lat)
            p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))] * 1000 if lats else None
            served = sum(1 for r in self.records[max(0, served_i - 500):offered_i]
                         if r["t_track"] is not None and r["t_track"] > t - 1 and r["status"] == "ok")
            served_i = offered_i
            row = {"t": round(t, 2), "offered_fps": offered_1s, "served_fps": served,
                   "p95_ms_10s": None if p95 is None else round(p95, 1)}
            if self.sampler is not None:
                try:
                    row.update(self.sampler())
                except Exception as error:  # keep sampling through API hiccups
                    row["sampler_error"] = str(error)[:120]
            self.timeline.append(row)
            if "active_resolution" in row:
                self.metrics.resolution.set(float(row["active_resolution"] or 0))
                self.metrics.replicas.labels(resolution="640").set(row.get("ready_640", 0))
                self.metrics.replicas.labels(resolution="1280").set(row.get("ready_1280", 0))
                self.metrics.cores.set(row.get("cores_in_use", 0))

    # run
    def run(self, progress_every=30.0, cooldown_s=0.0):
        self._records()
        self.t0 = time.perf_counter()
        self.t0_wall = time.time()
        # the optimizer reads this to know when the trace started
        (self.run_dir / "trace_start.json").write_text(json.dumps({"t0_wall": self.t0_wall}) + "\n", encoding="utf-8")
        sampler = threading.Thread(target=self._sample_loop, name="sampler", daemon=True)
        sampler.start()
        next_progress = progress_every
        for rec in self.records:
            delay = rec["t_sched"] - self.now()
            if delay > 0:
                time.sleep(delay)
            self.metrics.offered.inc()
            self.pool.submit(self._send, rec)
            if rec["t_sched"] >= next_progress:
                done = [r for r in self.records[:rec["idx"]] if r["status"] is not None]
                ok = sum(r["within_slo"] for r in done)
                print(f"  t={rec['t_sched']:5.0f} s  sent {rec['idx'] + 1}/{len(self.records)}  "
                      f"within SLO so far {100.0 * ok / max(1, len(done)):.1f}%", flush=True)
                next_progress += progress_every
        self.pool.shutdown(wait=True)
        if cooldown_s > 0:
            # keep recording the cluster after the trace (not used in the T4 metrics)
            print(f"  trace done; recording the cluster for {cooldown_s:.0f} s more (no frames)", flush=True)
            time.sleep(cooldown_s)
        time.sleep(1.2)
        self.stop.set()
        sampler.join(timeout=5)
        return self.write()

    def write(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "frames.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FRAME_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.records)
        fields = TIMELINE_FIELDS + sorted({k for row in self.timeline for k in row} - set(TIMELINE_FIELDS))
        with (self.run_dir / "timeline.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.timeline)
        tracks_dir = self.run_dir / "tracks"
        tracks_dir.mkdir(exist_ok=True)
        last_frame = {}
        roots = {}
        for rec in self.records:
            key = (rec["sequence"], rec["replay"])
            last_frame[key] = max(last_frame.get(key, 0), rec["frame_id"])
            roots[rec["sequence"]] = rec["root"]
        segments = []
        for (sequence, replay), last in sorted(last_frame.items()):
            path = tracks_dir / f"{sequence}__r{replay}.txt"
            rows = sorted(self.tracks.get((sequence, replay), []))
            with path.open("w", encoding="utf-8") as handle:
                for f, tid, left, top, w, h, conf in rows:
                    handle.write(f"{f},{tid},{left:.2f},{top:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1\n")
            segments.append({"sequence": sequence, "replay": replay, "last_frame": last, "file": path.name,
                             "root": roots.get(sequence, "test_slice")})
        counts = {}
        for rec in self.records:
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
        within = sum(r["within_slo"] for r in self.records)
        summary = {"frames": len(self.records), "status_counts": counts,
                   "slo_attainment_pct": 100.0 * within / max(1, len(self.records))}
        meta = json.loads((self.run_dir / "meta.json").read_text()) if (self.run_dir / "meta.json").is_file() else {}
        meta.update({"run": self.run_name, "t0_wall": self.t0_wall, "slo_s": self.slo_s,
                     "deadline_s": self.deadline_s, "segments": segments, "summary": summary})
        (self.run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return summary


def cluster_sampler():
    from m3 import cluster
    def sample():
        pods = cluster.pods_snapshot()
        det = [p for p in pods if p["stage"] == "detect"]
        return {
            "active_resolution": cluster.active_resolution(),
            "ready_640": sum(1 for p in det if p["resolution"] == "640" and p["ready"] and not p["terminating"]),
            "ready_1280": sum(1 for p in det if p["resolution"] == "1280" and p["ready"] and not p["terminating"]),
            "pods_640": sum(1 for p in det if p["resolution"] == "640"),
            "pods_1280": sum(1 for p in det if p["resolution"] == "1280"),
            "detector_cores": sum(p["cores"] for p in det),
            "cores_in_use": sum(p["cores"] for p in pods),
        }
    return sample


@dataclass(frozen=True)
class Item:
    stream_id: str
    sequence: str
    frame_id: int
    path: Path
    width: int
    height: int
    replay: int
    root: str


def round_robin(sequences, count, root):
    """Split count frames over the sequences in turn, each in frame order."""
    from common import image_frames
    lanes = {s.name: image_frames(s) for s in sequences}
    cursor = {s.name: 0 for s in sequences}
    replay = {s.name: 0 for s in sequences}
    out = []
    while len(out) < count:
        for s in sequences:
            if len(out) >= count:
                break
            if cursor[s.name] >= len(lanes[s.name]):
                cursor[s.name], replay[s.name] = 0, replay[s.name] + 1
            frame_id, path = lanes[s.name][cursor[s.name]]
            cursor[s.name] += 1
            out.append(Item(f"{s.name}#r{replay[s.name]}", s.name, frame_id, path, s.width, s.height,
                            replay[s.name], root))
    return out


def load_frames_drift(arrivals, switch_s, moving):
    """B2: test-slice frames before the switch, moving-camera frames after."""
    from common import load_sequence
    from slices import GUIDE_SEQUENCES, slice_dataset_root
    before = sum(1 for t in arrivals if t < switch_s)
    test = [load_sequence(slice_dataset_root("test"), name) for name in GUIDE_SEQUENCES]
    moving_seqs = [load_sequence(ROOT / "MOT17", name) for name in moving]
    items = round_robin(test, before, "test_slice") + round_robin(moving_seqs, len(arrivals) - before, "mot17")
    cache = {}
    return [(item, cache.setdefault(item.path, Path(item.path).read_bytes())) for item in items]


def load_frames(count):
    from loadgen.pool import equal_split_trace
    items = equal_split_trace(count)
    cache = {}
    out = []
    for item in items:
        if item.path not in cache:
            cache[item.path] = Path(item.path).read_bytes()
        out.append((item, cache[item.path]))
    return out


def play(run_dir, trace, slo_s, deadline_s=1.0, metrics_port=9102, extra_meta=None, cooldown_s=0.0):
    """Play a trace against the cluster and return the summary."""
    from m3 import cluster
    from services.lib.detect_router import DetectRouter
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"trace": {k: v for k, v in trace["meta"].items() if k != "rate_curve"},
            "rate_curve": trace["meta"].get("rate_curve"), "cooldown_s": cooldown_s, **(extra_meta or {})}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    from m3 import shape
    print(f"loading {len(trace['arrivals_s'])} frames ...", flush=True)
    if trace["meta"]["kind"] == "drift":
        frames = load_frames_drift(trace["arrivals_s"], trace["meta"]["switch_s"], trace["meta"]["moving_sequences"])
    else:
        frames = load_frames(len(trace["arrivals_s"]))
    router = DetectRouter.from_cluster(cluster.NS, refresh_s=0.2)
    channel = grpc.insecure_channel(cluster.track_address())
    player = Player(run_dir, trace["arrivals_s"], frames, router, mot_pb2_grpc.TrackerStub(channel),
                    slo_s, deadline_s, metrics=get_metrics(metrics_port, slo_s), sampler=cluster_sampler(),
                    run_name=f"{run_dir.name}-{int(time.time())}", shape_bounds=shape.load_bounds())
    summary = player.run(cooldown_s=cooldown_s)
    router.close()
    channel.close()
    return summary


def main():
    from m3 import trace as trace_mod
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", help="trace JSON from python -m m3.trace")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--deadline", type=float, default=1.0, help="per-frame timeout, seconds")
    parser.add_argument("--metrics-port", type=int, default=9102)
    parser.add_argument("--sla", default=str(ROOT / "docs" / "sla.json"))
    args = parser.parse_args()
    slo_s = float(json.loads(Path(args.sla).read_text(encoding="utf-8"))["slo_p95_s"])
    summary = play(args.run_dir, trace_mod.load(args.trace), slo_s, args.deadline, args.metrics_port)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
