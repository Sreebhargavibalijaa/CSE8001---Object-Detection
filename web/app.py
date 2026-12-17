"""MP4 demo: detect people, keep IDs, score A1–A4.

Run from the repository root:
    pip install fastapi uvicorn python-multipart
    python web/app.py
Then open http://127.0.0.1:8001
"""

from __future__ import annotations

import json
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from web.pipeline import CONFIGS, run_clip  # noqa: E402

JOBS = ROOT / "web" / "jobs"
STATIC = ROOT / "web" / "static"
JOBS.mkdir(parents=True, exist_ok=True)

STATE = {}
LOCK = threading.Lock()

app = FastAPI(title="TRACEFIELD · CSE 8001")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def set_job(job_id, **fields):
    with LOCK:
        STATE.setdefault(job_id, {})
        STATE[job_id].update(fields)


def run_job(job_id, video_path, work, detector, imgsz, tracker, max_frames, conf):
    def progress(stage, done, total):
        set_job(job_id, status="running", stage=stage, done=done, total=total)

    try:
        set_job(job_id, status="running", stage="frames", done=0, total=max_frames)
        result = run_clip(
            video_path, work, detector=detector, imgsz=imgsz, tracker=tracker,
            max_frames=max_frames, conf=conf, progress=progress,
        )
        (work / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        set_job(job_id, status="done", stage="done", result=result, done=1, total=1)
    except Exception as error:
        set_job(job_id, status="error", error=str(error), trace=traceback.format_exc())


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    detector: str = Form("yolo26n"),
    imgsz: int = Form(640),
    tracker: str = Form("bytetrack"),
    max_frames: int = Form(90),
    conf: float = Form(0.25),
):
    if not file.filename or not file.filename.lower().endswith(".mp4"):
        raise HTTPException(400, "Upload an .mp4 file.")
    if detector not in {"yolo26n", "fasterrcnn"}:
        raise HTTPException(400, "detector must be yolo26n or fasterrcnn")
    if tracker not in CONFIGS:
        raise HTTPException(400, f"tracker must be one of {list(CONFIGS)}")
    imgsz = 640 if imgsz not in (640, 960, 1280) else imgsz
    max_frames = max(8, min(int(max_frames), 240))
    job_id = uuid.uuid4().hex[:12]
    work = JOBS / job_id
    work.mkdir(parents=True, exist_ok=True)
    video_path = work / "input.mp4"
    video_path.write_bytes(await file.read())
    if video_path.stat().st_size > 80 * 1024 * 1024:
        raise HTTPException(400, "File is larger than 80 MB.")
    set_job(job_id, status="queued", filename=file.filename)
    thread = threading.Thread(
        target=run_job,
        args=(job_id, video_path, work, detector, imgsz, tracker, max_frames, conf),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with LOCK:
        payload = STATE.get(job_id)
    if not payload:
        raise HTTPException(404, "Unknown job.")
    return payload


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str):
    path = JOBS / job_id / "tracked.mp4"
    if not path.is_file():
        raise HTTPException(404, "Video not ready.")
    return FileResponse(path, media_type="video/mp4", filename="tracked.mp4")


@app.get("/api/jobs/{job_id}/strip/{frame_id}")
def job_strip(job_id: str, frame_id: int):
    path = JOBS / job_id / "strip" / f"{int(frame_id):06d}.jpg"
    if not path.is_file():
        raise HTTPException(404, "Frame not ready.")
    return FileResponse(path, media_type="image/jpeg")


if __name__ == "__main__":
    import os
    import uvicorn
    os.chdir(ROOT)
    uvicorn.run("web.app:app", host="127.0.0.1", port=8001, reload=False)
