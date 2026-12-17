"""Run detect → track → A1–A4 on an uploaded MP4 (no MOT17 ground truth, so no HOTA)."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "mot_pipeline (Object_Detection + Tracking)"
sys.path[:0] = [str(PIPE), str(ROOT)]

from detect import build_detector  # noqa: E402
from evaluate import required_assertions  # noqa: E402
from track import FrameDetections, build_tracker, track_color  # noqa: E402

CONFIGS = {
    "bytetrack": PIPE / "configs" / "bytetrack.yaml",
    "bytetrack-low": PIPE / "configs" / "bytetrack_low.yaml",
    "bytetrack-long": PIPE / "configs" / "bytetrack_long.yaml",
    "ocsort": PIPE / "configs" / "ocsort.yaml",
}


@dataclass
class Clip:
    name: str
    width: int
    height: int
    seq_length: int
    frame_rate: float

    def frame_limit(self, max_frames=None):
        if max_frames is None:
            return self.seq_length
        return min(self.seq_length, max_frames)


def extract_frames(video_path: Path, frame_dir: Path, max_frames: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the MP4. Try another file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    index = 0
    while len(frames) < max_frames:
        ok, image = cap.read()
        if not ok:
            break
        index += 1
        path = frame_dir / f"{index:06d}.jpg"
        cv2.imwrite(str(path), image)
        frames.append((index, path, image.shape[1], image.shape[0]))
    cap.release()
    if not frames:
        raise ValueError("No frames could be read from that video.")
    width = frames[0][2]
    height = frames[0][3]
    clip = Clip(name=video_path.stem, width=width, height=height,
                seq_length=len(frames), frame_rate=float(fps))
    return clip, frames


def detect_frames(frames, detector, imgsz, device, conf, progress=None):
    tag, detect = build_detector(
        detector, conf, device, imgsz,
        ROOT / "yolo26n.pt", "facebook/detr-resnet-50", 1,
    )
    detections = {}
    started = time.perf_counter()
    n = len(frames)
    for i, (frame_id, path, _, _) in enumerate(frames, start=1):
        boxes = detect(path)
        detections[frame_id] = [
            (float(x1), float(y1), float(x2), float(y2), float(score), 0.0)
            for x1, y1, x2, y2, score in boxes
        ]
        if progress:
            progress("detect", i, n)
    elapsed = time.perf_counter() - started
    fps = n / elapsed if elapsed else 0.0
    n_boxes = sum(len(v) for v in detections.values())
    return tag, detections, fps, n_boxes, elapsed


def track_frames(detections, n_frames, tracker_key):
    yaml_path = CONFIGS[tracker_key]
    name = "ocsort" if tracker_key == "ocsort" else "bytetrack"
    tracker = build_tracker(name, yaml_path)
    tracks = []
    for frame in range(1, n_frames + 1):
        outputs = tracker.update(FrameDetections(detections.get(frame, [])))
        for x1, y1, x2, y2, track_id, confidence, *_ in outputs:
            tracks.append((
                frame, int(track_id), float(x1), float(y1),
                float(x2 - x1), float(y2 - y1), float(confidence),
            ))
    return tracks


def color_hex(track_id: int) -> str:
    blue, green, red = track_color(track_id)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _scale(image):
    return max(image.shape[1] / 1280.0, image.shape[0] / 720.0, 0.7)


def _draw_corners(image, x1, y1, x2, y2, color, length, thickness):
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    length = int(length)
    thickness = max(1, int(thickness))
    cv2.line(image, (x1, y1), (x1 + length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1, y1), (x1, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y1), (x2 - length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y1), (x2, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1, y2), (x1 + length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1, y2), (x1, y2 - length), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y2), (x2 - length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y2), (x2, y2 - length), color, thickness, cv2.LINE_AA)


def _draw_identity(image, left, top, width, height, track_id, scale):
    color = track_color(track_id)
    x1, y1 = round(left), round(top)
    x2, y2 = round(left + width), round(top + height)
    wash = image.copy()
    cv2.rectangle(wash, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(wash, 0.14, image, 0.86, 0, image)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, max(1, int(1.4 * scale)), cv2.LINE_AA)
    arm = max(10, int(0.16 * min(x2 - x1, y2 - y1)))
    _draw_corners(image, x1, y1, x2, y2, color, arm, 2.2 * scale)
    label = f"ID {track_id:02d}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45 * scale
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
    pad = int(5 * scale)
    ly1 = max(0, y1 - th - 2 * pad)
    cv2.rectangle(image, (x1, ly1), (x1 + tw + 2 * pad, y1), color, -1)
    cv2.putText(image, label, (x1 + pad, y1 - pad), font, font_scale, (12, 14, 18),
                max(1, int(scale)), cv2.LINE_AA)


def _draw_occupancy(image, series, current, scale):
    height, width = image.shape[:2]
    bar_h = max(36, int(48 * scale))
    y0 = height - bar_h
    overlay = image.copy()
    cv2.rectangle(overlay, (0, y0), (width, height), (10, 12, 16), -1)
    cv2.addWeighted(overlay, 0.72, image, 0.28, 0, image)
    if not series:
        return
    peak = max(series) or 1
    shown = series[:current]
    if len(shown) < 2:
        return
    pts = []
    span = max(len(series) - 1, 1)
    for i, value in enumerate(shown):
        x = int(i / span * (width - 24)) + 12
        y = y0 + bar_h - 8 - int(value / peak * (bar_h - 16))
        pts.append((x, y))
    fill = np.array([(pts[0][0], height - 4), *pts, (pts[-1][0], height - 4)], dtype=np.int32)
    wash = image.copy()
    cv2.fillPoly(wash, [fill], (80, 190, 210))
    cv2.addWeighted(wash, 0.28, image, 0.72, 0, image)
    cv2.polylines(image, [np.array(pts, dtype=np.int32)], False, (232, 197, 71),
                  max(1, int(1.6 * scale)), cv2.LINE_AA)


def _draw_hud(image, label, frame_id, total, live_count, unique_count, scale):
    height, width = image.shape[:2]
    bar = max(34, int(42 * scale))
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (width, bar), (10, 12, 16), -1)
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)
    cv2.rectangle(image, (0, bar - 2), (width, bar), (232, 197, 71), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.48 * scale
    text = f"TRACEFIELD  ·  {label}  ·  FRAME {frame_id:03d}/{total:03d}  ·  LIVE {live_count}  ·  IDS {unique_count}"
    cv2.putText(image, text, (int(14 * scale), int(bar * 0.68)), font, fs,
                (243, 238, 228), max(1, int(scale)), cv2.LINE_AA)
    margin = int(18 * scale)
    tick = int(22 * scale)
    gold = (71, 197, 232)
    _draw_corners(image, margin, bar + 8, width - margin, height - max(40, int(52 * scale)),
                  gold, tick, max(1, int(1.4 * scale)))


def _ffmpeg_bin():
    """Browsers will not play OpenCV's mp4v file. Prefer a system ffmpeg, then the wheel."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()


def render_video(clip, frames, tracks, output: Path, label: str, strip_dir: Path | None = None):
    grouped = defaultdict(list)
    occupancy = []
    seen = set()
    for row in tracks:
        grouped[row[0]].append(row)
    for frame_id in range(1, clip.seq_length + 1):
        live = grouped.get(frame_id, [])
        occupancy.append(len(live))
        seen.update(row[1] for row in live)
    tmp = output.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(
        str(tmp), cv2.VideoWriter_fourcc(*"mp4v"),
        max(clip.frame_rate, 1.0), (clip.width, clip.height),
    )
    strip_ids = []
    if strip_dir is not None:
        strip_dir.mkdir(parents=True, exist_ok=True)
        count = min(10, len(frames))
        picks = {int(round(i * (len(frames) - 1) / max(count - 1, 1))) for i in range(count)}
    else:
        picks = set()
    for index, (frame_id, path, _, _) in enumerate(frames):
        image = cv2.imread(str(path))
        if image is None:
            continue
        scale = _scale(image)
        live = grouped.get(frame_id, [])
        for _, track_id, left, top, width, height, _ in live:
            _draw_identity(image, left, top, width, height, track_id, scale)
        _draw_hud(image, label, frame_id, clip.seq_length, len(live), len(seen), scale)
        _draw_occupancy(image, occupancy, frame_id, scale)
        writer.write(image)
        if index in picks:
            out = strip_dir / f"{frame_id:06d}.jpg"
            cv2.imwrite(str(out), image, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            strip_ids.append(frame_id)
    writer.release()
    ffmpeg = _ffmpeg_bin()
    if ffmpeg:
        encoded = subprocess.run(
            [ffmpeg, "-y", "-i", str(tmp),
             "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(output)],
            check=False, capture_output=True,
        )
        if encoded.returncode == 0 and output.is_file() and output.stat().st_size > 0:
            tmp.unlink(missing_ok=True)
            return strip_ids
        output.unlink(missing_ok=True)
    tmp.replace(output)
    return strip_ids


def run_clip(video_path: Path, work: Path, detector="yolo26n", imgsz=640,
             tracker="bytetrack", max_frames=90, conf=0.25, device="auto",
             progress=None):
    work.mkdir(parents=True, exist_ok=True)
    clip, frames = extract_frames(video_path, work / "frames", max_frames)
    if progress:
        progress("frames", clip.seq_length, clip.seq_length)
    tag, detections, det_fps, n_boxes, det_s = detect_frames(
        frames, detector, imgsz, device, conf, progress)
    if progress:
        progress("track", 0, clip.seq_length)
    tracks = track_frames(detections, clip.seq_length, tracker)
    if progress:
        progress("track", clip.seq_length, clip.seq_length)
    assertions = required_assertions(clip, tracks)
    per_id = defaultdict(list)
    occupancy = [0] * clip.seq_length
    for frame, track_id, left, top, width, height, confidence in tracks:
        occupancy[frame - 1] += 1
        per_id[track_id].append((frame, confidence, width * height))
    identities = []
    for track_id in sorted(per_id):
        rows = per_id[track_id]
        identities.append({
            "id": int(track_id),
            "color": color_hex(int(track_id)),
            "frames": len(rows),
            "first": int(rows[0][0]),
            "last": int(rows[-1][0]),
            "mean_conf": round(sum(r[1] for r in rows) / len(rows), 3),
        })
    peak = max(occupancy) if occupancy else 0
    out_video = work / "tracked.mp4"
    label = f"{tag} + {tracker}"
    strip = render_video(clip, frames, tracks, out_video, label, work / "strip")
    return {
        "clip": {
            "name": clip.name,
            "width": clip.width,
            "height": clip.height,
            "frames": clip.seq_length,
            "fps": round(clip.frame_rate, 2),
        },
        "config": {
            "detector": tag,
            "tracker": tracker,
            "imgsz": imgsz,
            "conf": conf,
            "max_frames": max_frames,
        },
        "counts": {
            "detections": n_boxes,
            "track_rows": len(tracks),
            "unique_ids": len(identities),
            "peak_people": peak,
            "mean_people": round(sum(occupancy) / max(clip.seq_length, 1), 2),
        },
        "timing": {
            "detect_seconds": round(det_s, 2),
            "detect_fps": round(det_fps, 2),
        },
        "assertions": {key: (round(value, 2) if isinstance(value, float) else value)
                       for key, value in assertions.items()},
        "occupancy": occupancy,
        "identities": identities,
        "strip": strip,
        "note": "HOTA / MOTA need MOT17 ground truth. Uploaded MP4s are scored with A1–A4 only.",
        "video": "tracked.mp4",
    }
