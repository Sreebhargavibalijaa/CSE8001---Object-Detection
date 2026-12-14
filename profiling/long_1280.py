"""Five-minute SLO throughput of one YOLO26n-1280 replica.

One replica, 2 cores and 3 cores. Load is the three Guide test-slice streams
(MOT17-02, 04, 09), each in frame order. The offered rate is the total frame
rate, divided equally across the three streams. Each core count is its own
process so OpenMP sees the thread cap before the libraries start. A single
worker runs the model.

  python -m profiling.long_1280 --cores 2 3 --seconds 300
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "mot_pipeline (Object_Detection + Tracking)"
CORES = int(os.environ.get("LONG1280_CORES", "1"))
os.environ["OMP_NUM_THREADS"] = str(CORES)
os.environ["MKL_NUM_THREADS"] = str(CORES)
os.environ["OPENBLAS_NUM_THREADS"] = str(CORES)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--seconds", type=float, default=300.0)
    parser.add_argument("--sample", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo26n.pt")
    parser.add_argument("--dataset", type=Path, default=ROOT / "MOT17")
    parser.add_argument("--sla", type=Path, default=ROOT / "docs" / "sla.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "profile" / "t6_1280_long.json")
    parser.add_argument("--offer", type=float, default=None,
                        help="run one offered rate (frames/s) and merge it into the saved row")
    return parser.parse_args()


def spawn(args):
    for cores in args.cores:
        env = os.environ.copy()
        env["LONG1280_CHILD"] = "1"
        env["LONG1280_CORES"] = str(cores)
        env["OMP_NUM_THREADS"] = str(cores)
        env["MKL_NUM_THREADS"] = str(cores)
        env["OPENBLAS_NUM_THREADS"] = str(cores)
        cmd = [
            sys.executable, "-m", "profiling.long_1280",
            "--cores", str(cores),
            "--seconds", str(args.seconds),
            "--sample", str(args.sample),
            "--imgsz", str(args.imgsz),
            "--weights", str(args.weights),
            "--dataset", str(args.dataset),
            "--sla", str(args.sla),
            "--out", str(args.out),
        ]
        if args.offer is not None:
            cmd.extend(["--offer", str(args.offer)])
        subprocess.check_call(cmd, cwd=ROOT, env=env)
    payload = json.loads(args.out.read_text(encoding="utf-8"))
    for row in payload["results"]:
        print(f"1280 px, 1 replica, {row['cores']} cores: "
              f"{row['max_frames_per_s']:.3f} frames/s within the SLO")


class Replica:
    def __init__(self, predict, torch_mod):
        self.predict = predict
        self.torch = torch_mod
        self.jobs = queue.Queue()
        self.thread = threading.Thread(target=self._loop, name="replica", daemon=True)
        self.thread.start()

    def _loop(self):
        import cv2
        import numpy as np
        while True:
            job = self.jobs.get()
            if job is None:
                return
            self.torch.set_num_threads(CORES)
            started = time.perf_counter()
            try:
                image = cv2.imdecode(np.frombuffer(job["jpeg"], dtype=np.uint8), cv2.IMREAD_COLOR)
                job["boxes"] = self.predict(image)
                job["error"] = None
            except Exception as error:
                job["error"] = error
            self.torch.set_num_threads(CORES)
            job["started"] = started
            job["finished"] = time.perf_counter()
            callback = job.get("on_done")
            if job.get("done") is not None:
                job["done"].set()
            if callback is not None:
                callback(job)

    def submit(self, jpeg, on_done):
        """Enqueue without waiting, so one scheduler thread can keep the offered rate."""
        self.jobs.put({"jpeg": jpeg, "on_done": on_done})

    def send(self, jpeg):
        enqueued = time.perf_counter()
        job = {"jpeg": jpeg, "done": threading.Event()}
        self.jobs.put(job)
        job["done"].wait()
        if job["error"] is not None:
            raise job["error"]
        return {
            "queue_s": max(0.0, job["started"] - enqueued),
            "infer_s": job["finished"] - job["started"],
            "serdes_s": 0.0,
        }

    def close(self):
        self.jobs.put(None)


def test_streams(dataset_root):
    sys.path[:0] = [str(PIPELINE), str(ROOT)]
    from common import load_sequence
    from slices import SEQUENCE_LENGTHS, slice_window

    streams = []
    for name, length in SEQUENCE_LENGTHS.items():
        sequence = load_sequence(dataset_root, name)
        start, end = slice_window(length, "test")
        frames = []
        for frame in range(start, end + 1):
            path = sequence.image_directory / f"{frame:06d}{sequence.image_extension}"
            if not path.is_file():
                raise FileNotFoundError(path)
            frames.append({"stream": name, "frame_id": frame - start + 1, "path": path})
        streams.append(frames)
    return streams


def trace(streams, count):
    cursors = [0, 0, 0]
    replay = [0, 0, 0]
    out = []
    while len(out) < count:
        for index, frames in enumerate(streams):
            if cursors[index] >= len(frames):
                cursors[index] = 0
                replay[index] += 1
            item = dict(frames[cursors[index]])
            item["stream_id"] = f"{item['stream']}#r{replay[index]}"
            out.append(item)
            cursors[index] += 1
            if len(out) >= count:
                break
    return out


def jpeg_cache(streams):
    cache = {}
    for frames in streams:
        for item in frames:
            path = item["path"]
            if path not in cache:
                cache[path] = path.read_bytes()
    return cache


def load_model(weights, imgsz):
    import torch
    from ultralytics import YOLO
    # select_device() resets torch to min(8, cpu_count-1) on every CPU predict.
    # Pin that call, and every later one, to this replica's core count.
    real_set = torch.set_num_threads
    def pinned(_n, _real=real_set):
        _real(CORES)
    torch.set_num_threads = pinned
    pinned(CORES)
    try:
        import cv2
        cv2.setNumThreads(CORES)
    except Exception:
        pass
    print(f"cores={CORES} OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} "
          f"torch threads={torch.get_num_threads()}", flush=True)
    model = YOLO(str(weights), task="detect")

    def predict(image):
        torch.set_num_threads(CORES)
        result = model.predict(source=image, classes=[0], device="cpu", imgsz=imgsz,
                               conf=0.01, verbose=False)[0]
        return len(result.boxes)

    return predict, torch


def frame_count(rate, seconds):
    """Frames so the last one is scheduled at or after `seconds`."""
    return max(1, int(math.ceil(rate * seconds)) + 1)


def run_offered(replica, items, jpegs, rate, slo_s):
    from loadgen.open_loop import summarize

    # One scheduler thread sleeps until each frame's slot, then enqueues.
    # The replica is still a single worker. A thread per frame (thousands) was
    # leaving that worker with about one core.
    records = [None] * len(items)
    lock = threading.Lock()
    finished = threading.Event()
    left = {"n": len(items)}

    def finish(index, scheduled, started, job):
        done_at = time.perf_counter()
        row = {
            "ok": job["error"] is None,
            "scheduled": scheduled,
            "started": started,
            "done": done_at,
            "latency_s": done_at - started,
        }
        if job["error"] is None:
            row["queue_s"] = max(0.0, job["started"] - started)
            row["infer_s"] = job["finished"] - job["started"]
            row["serdes_s"] = 0.0
        else:
            row["error"] = str(job["error"])
        records[index] = row
        with lock:
            left["n"] -= 1
            if left["n"] == 0:
                finished.set()

    t0 = time.perf_counter()
    for index, item in enumerate(items):
        scheduled = t0 + index / float(rate)
        wait = scheduled - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        started = time.perf_counter()
        replica.submit(
            jpegs[item["path"]],
            lambda job, index=index, scheduled=scheduled, started=started:
                finish(index, scheduled, started, job),
        )
    if not items:
        finished.set()
    finished.wait()
    summary = summarize(records)
    summary["target_rps"] = rate
    summary["meets_slo"] = bool(
        summary["errors"] == 0 and summary["p95_s"] is not None and summary["p95_s"] <= slo_s)
    return summary


def measure(args, slo_s, streams, jpegs):
    from loadgen.open_loop import percentile
    predict, torch_mod = load_model(args.weights, args.imgsz)
    replica = Replica(predict, torch_mod)
    for item in trace(streams, 2):
        replica.send(jpegs[item["path"]])
    print(f"cores={CORES} after warmup torch threads={torch_mod.get_num_threads()}", flush=True)
    sample = []
    for item in trace(streams, args.sample):
        t0 = time.perf_counter()
        replica.send(jpegs[item["path"]])
        sample.append(time.perf_counter() - t0)
    service_p95 = percentile(sample, 95)
    service_mean = sum(sample) / len(sample)
    print(f"cores={CORES} closed-loop n={len(sample)} mean={service_mean * 1000:.0f} ms "
          f"p95={service_p95 * 1000:.0f} ms", flush=True)
    runs = []
    best = None
    if args.offer is not None:
        rate = float(args.offer)
        count = frame_count(rate, args.seconds)
        print(f"cores={CORES} offered {args.seconds:.0f}s at {rate:.3f} frames/s "
              f"({count} frames, {count / 3:.0f} per stream)", flush=True)
        summary = run_offered(replica, trace(streams, count), jpegs, rate, slo_s)
        runs.append(summary)
        print(f"  p95={summary['p95_ms']:.0f} ms achieved={summary['achieved_rps']:.3f} "
              f"{'MEETS' if summary['meets_slo'] else 'misses'}", flush=True)
        best = rate if summary["meets_slo"] else None
        replica.close()
        return {
            "cores": CORES,
            "replicas": 1,
            "imgsz": args.imgsz,
            "seconds": args.seconds,
            "service_mean_ms": service_mean * 1000,
            "service_p95_ms": service_p95 * 1000,
            "max_frames_per_s": 0.0 if best is None else best,
            "runs": runs,
        }
    if service_p95 > slo_s:
        rate = min(1.0, 0.5 / max(service_mean, 1e-3))
        print(f"cores={CORES} service p95 above SLO; {args.seconds:.0f}s at {rate:.2f} frames/s",
              flush=True)
        runs.append(run_offered(replica, trace(streams, frame_count(rate, args.seconds)),
                                jpegs, rate, slo_s))
    else:
        rate = 0.8 / service_mean
        for attempt in range(2):
            count = frame_count(rate, args.seconds)
            print(f"cores={CORES} run {attempt + 1}: {args.seconds:.0f}s at {rate:.3f} frames/s "
                  f"({count} frames, {count / 3:.0f} per stream)", flush=True)
            summary = run_offered(replica, trace(streams, count), jpegs, rate, slo_s)
            runs.append(summary)
            print(f"  p95={summary['p95_ms']:.0f} ms achieved={summary['achieved_rps']:.3f} "
                  f"{'MEETS' if summary['meets_slo'] else 'misses'}", flush=True)
            if summary["meets_slo"]:
                if best is None or rate > best:
                    best = rate
                if summary["p95_s"] >= 0.85 * slo_s:
                    break
                # Next offer is higher, capped near the closed-loop service rate.
                nxt = min(rate * 1.25, 0.95 / service_mean)
                if nxt <= rate * 1.02:
                    break
                rate = nxt
            elif best is not None:
                break
            else:
                rate = rate * 0.65
    replica.close()
    return {
        "cores": CORES,
        "replicas": 1,
        "imgsz": args.imgsz,
        "seconds": args.seconds,
        "service_mean_ms": service_mean * 1000,
        "service_p95_ms": service_p95 * 1000,
        "max_frames_per_s": 0.0 if best is None else best,
        "runs": runs,
    }


def save(path, row, slo_ms, merge_runs=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {
            "hardware": platform.platform(),
            "slo_p95_ms": slo_ms,
            "load": ("three test-slice streams MOT17-02/04/09, total frame rate split "
                     "equally, each stream in frame order"),
            "results": [],
        }
    if merge_runs:
        existing = next((item for item in payload["results"] if item["cores"] == row["cores"]), None)
        if existing is not None:
            existing["runs"].extend(row["runs"])
            meeting = [run["target_rps"] for run in existing["runs"] if run.get("meets_slo")]
            existing["max_frames_per_s"] = max(meeting) if meeting else 0.0
            row = existing
    payload["results"] = [item for item in payload["results"] if item["cores"] != row["cores"]]
    payload["results"].append(row)
    payload["results"].sort(key=lambda item: item["cores"])
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}", flush=True)


def main():
    args = parse_args()
    if args.seconds < 300:
        raise SystemExit("runs must be at least 5 minutes (300 seconds)")
    if os.environ.get("LONG1280_CHILD") != "1":
        spawn(args)
        return
    if args.cores != [CORES]:
        raise SystemExit(f"child pinned to {CORES} cores, got --cores {args.cores}")
    sla = json.loads(args.sla.read_text(encoding="utf-8"))
    slo_s = float(sla["slo_p95_s"])
    streams = test_streams(args.dataset)
    print("streams: " + ", ".join(
        f"{frames[0]['stream']} {len(frames)} frames" for frames in streams), flush=True)
    print(f"reading JPEGs for one {CORES}-core replica...", flush=True)
    jpegs = jpeg_cache(streams)
    print(f"=== one replica, {CORES} cores, imgsz {args.imgsz} ===", flush=True)
    row = measure(args, slo_s, streams, jpegs)
    save(args.out, row, slo_s * 1000, merge_runs=args.offer is not None)


if __name__ == "__main__":
    main()
