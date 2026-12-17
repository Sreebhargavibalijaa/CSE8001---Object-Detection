"""TRACEFIELD Streamlit demo: upload an MP4, detect people, keep IDs, score A1–A4.

Run from the repository root:
    streamlit run web/streamlit_app.py
Then open http://127.0.0.1:8501
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from web.pipeline import run_clip

JOBS = ROOT / "web" / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)
FAVICON = ROOT / "web" / "static" / "favicon.svg"

DETECTORS = {
    "YOLO26n": "yolo26n",
    "FRCNN-320": "fasterrcnn",
}
SIZES = {"640 SLA": 640, "960": 960, "1280 recall": 1280}
TRACKERS = {
    "ByteTrack": "bytetrack",
    "ByteTrack low": "bytetrack-low",
    "ByteTrack long": "bytetrack-long",
    "OC-SORT": "ocsort",
}
STAGES = ["frames", "detect", "track", "done"]
STAGE_LABEL = {
    "frames": "01 unpack",
    "detect": "02 detect",
    "track": "03 bind IDs",
    "done": "04 assert",
}

CSS = """
@import url("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Syne:wght@700;800&display=swap");
html, body, [data-testid="stAppViewContainer"] {
  background: #07090c;
  color: #f3eee4;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.1rem; max-width: 1320px; }
[data-testid="stSidebar"] {
  background: #10161e;
  border-right: 1px solid rgba(232,197,71,.18);
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
h1, h2, h3 { font-family: Syne, sans-serif !important; letter-spacing: .08em; }
.tf-brand { font-family: Syne, sans-serif; font-weight: 800; letter-spacing: .18em; font-size: 1.35rem; margin: 0; }
.tf-kicker { color: #e8c547; letter-spacing: .28em; font-size: .68rem; margin: .2rem 0 .55rem; }
.tf-lede { color: #8ea0b3; font-size: .82rem; max-width: 42rem; line-height: 1.5; }
.tf-rail { display: grid; grid-template-columns: repeat(4, 1fr); gap: .4rem; margin: .4rem 0 1rem; }
.tf-step {
  border: 1px solid #243140; padding: .45rem .5rem; font-size: .68rem;
  letter-spacing: .1em; color: #8ea0b3; text-align: center;
}
.tf-step.on { background: #4ce0c8; color: #07090c; border-color: #4ce0c8; }
.tf-step.done { color: #e8c547; border-color: #e8c547; }
.tf-hero {
  font-family: Syne, sans-serif; font-size: 3.2rem; line-height: .9;
  letter-spacing: 0; font-variant-numeric: tabular-nums; margin: 0 0 .2rem;
}
.tf-hero span { display: block; font-family: "IBM Plex Mono", monospace; color: #8ea0b3;
  font-size: .68rem; letter-spacing: .16em; margin-top: .45rem; }
.tf-chip {
  display: inline-flex; align-items: center; gap: .4rem;
  border: 1px solid #243140; padding: .22rem .5rem; margin: .15rem .15rem 0 0;
  font-size: .75rem;
}
.tf-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.tf-rings { display: grid; grid-template-columns: repeat(4, 1fr); gap: .5rem; }
.tf-ring { text-align: center; color: #8ea0b3; font-size: .62rem; letter-spacing: .08em; }
.tf-note { color: #8ea0b3; font-size: .75rem; line-height: 1.45; }
.stButton>button {
  background: linear-gradient(90deg, #e8c547, #f3de86);
  color: #07090c; border: 0; font-family: Syne, sans-serif;
  font-weight: 800; letter-spacing: .16em; width: 100%;
}
[data-testid="stMetric"] { background: #10161e; border: 1px solid #243140; padding: .6rem .7rem; }
div[data-testid="stMetricValue"] { font-family: Syne, sans-serif; color: #e8c547; }
"""


def inject_css():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def rings_html(assertions: dict) -> str:
    items = [
        ("A1 motion", assertions.get("A1_pass_rate", 0)),
        ("A2 shape", assertions.get("A2_pass_rate", 0)),
        ("A3 count", assertions.get("A3_pass_rate", 0)),
        ("A4 frame", assertions.get("A4_pass_rate", 0)),
    ]
    circ = 2 * 3.14159 * 16
    parts = []
    for label, value in items:
        value = float(value or 0)
        offset = circ - (max(0, min(100, value)) / 100) * circ
        color = "#4ce0c8" if value >= 80 else "#e8c547" if value >= 50 else "#ff5d8f"
        parts.append(
            f'<div class="tf-ring"><svg viewBox="0 0 40 40">'
            f'<circle cx="20" cy="20" r="16" fill="none" stroke="#1c2833" stroke-width="3"/>'
            f'<circle cx="20" cy="20" r="16" fill="none" stroke="{color}" stroke-width="3" '
            f'stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}" stroke-linecap="round" '
            f'transform="rotate(-90 20 20)"/>'
            f'<text x="20" y="23" text-anchor="middle" fill="#f3eee4" font-size="8">'
            f"{int(round(value))}</text></svg>{label}</div>"
        )
    return f'<div class="tf-rings">{"".join(parts)}</div>'


def rail_html(stage: str) -> str:
    now = STAGES.index(stage) if stage in STAGES else -1
    cells = []
    for i, name in enumerate(STAGES):
        klass = "tf-step"
        if i < now:
            klass += " done"
        if i == now:
            klass += " on"
        cells.append(f'<div class="{klass}">{STAGE_LABEL[name]}</div>')
    return f'<div class="tf-rail">{"".join(cells)}</div>'


def occupancy_chart(series):
    import altair as alt

    if not series:
        st.caption("Occupancy appears after a trace.")
        return
    data = [{"frame": i + 1, "people": int(v)} for i, v in enumerate(series)]
    chart = (
        alt.Chart(alt.Data(values=data))
        .mark_area(color="#4ce0c8", opacity=0.28, line={"color": "#e8c547", "strokeWidth": 2})
        .encode(
            x=alt.X("frame:Q", title="FRAME"),
            y=alt.Y("people:Q", title="LIVE PEOPLE"),
        )
        .properties(height=180)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor="#8ea0b3", titleColor="#e8c547", gridColor="#1c2833")
    )
    st.altair_chart(chart, use_container_width=True)


st.set_page_config(
    page_title="TRACEFIELD · keep the person, keep the ID",
    page_icon=str(FAVICON) if FAVICON.is_file() else "🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.work = None
    st.session_state.stage = None
    st.session_state.error = None

st.markdown(
    '<p class="tf-brand">TRACEFIELD</p>'
    '<p class="tf-kicker">CSE 8001 · MILESTONE 2 · LIVE TRACE</p>'
    '<p class="tf-lede">Drop an MP4. Same pretrained detect → track stack as MOT17. '
    "We keep identities, draw occupancy, and score A1–A4. HOTA stays on labeled sequences.</p>",
    unsafe_allow_html=True,
)
st.markdown(rail_html(st.session_state.stage or ""), unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ARM THE PIPELINE")
    uploaded = st.file_uploader("Street / pedestrian MP4", type=["mp4"])
    detector_label = st.radio("Detector", list(DETECTORS), horizontal=True)
    size_label = st.radio("Letterbox", list(SIZES), horizontal=True)
    tracker_label = st.radio("Tracker", list(TRACKERS))
    max_frames = st.slider("Horizon (frames)", 8, 240, 60)
    st.caption("CPU YOLO is slow. 60 frames is the honest demo. 1280 keeps small people after letterbox.")
    run = st.button("RUN THE TRACE", type="primary")

if run:
    if uploaded is None:
        st.error("Drop an MP4 into the sidebar first.")
    elif uploaded.size > 80 * 1024 * 1024:
        st.error("File is larger than 80 MB.")
    else:
        job_id = uuid.uuid4().hex[:12]
        work = JOBS / job_id
        work.mkdir(parents=True, exist_ok=True)
        video_path = work / "input.mp4"
        video_path.write_bytes(uploaded.getbuffer())
        stage_box = st.empty()
        bar = st.progress(0, text="Unpacking frames")

        def progress(stage, done, total):
            st.session_state.stage = stage
            stage_box.markdown(rail_html(stage), unsafe_allow_html=True)
            fraction = done / max(total, 1)
            names = {
                "frames": "Unpacking frames",
                "detect": "Detecting people",
                "track": "Binding identities",
            }
            bar.progress(min(1.0, fraction), text=f"{names.get(stage, stage)} · {int(100 * fraction)}%")

        try:
            result = run_clip(
                video_path,
                work,
                detector=DETECTORS[detector_label],
                imgsz=SIZES[size_label],
                tracker=TRACKERS[tracker_label],
                max_frames=max_frames,
                progress=progress,
            )
            st.session_state.result = result
            st.session_state.work = str(work)
            st.session_state.stage = "done"
            st.session_state.error = None
            bar.progress(1.0, text="Trace complete")
            stage_box.markdown(rail_html("done"), unsafe_allow_html=True)
        except Exception as error:
            st.session_state.error = str(error)
            st.session_state.result = None
            st.exception(error)

if st.session_state.error and not st.session_state.result:
    st.error(st.session_state.error)

result = st.session_state.result
work = Path(st.session_state.work) if st.session_state.work else None

left, right = st.columns((1.45, 1), gap="large")
with left:
    video = work / "tracked.mp4" if work else None
    if video and video.is_file():
        st.video(str(video))
    else:
        st.info("Viewfinder idle. Arm a pedestrian clip in the sidebar, then run the trace.")
    if result and result.get("strip") and work:
        st.caption("FILMSTRIP · click a frame in the player after it loads")
        thumbs = st.columns(min(len(result["strip"]), 10))
        for thumb, frame_id in zip(thumbs, result["strip"]):
            path = work / "strip" / f"{int(frame_id):06d}.jpg"
            if path.is_file():
                thumb.image(str(path), caption=f"f{frame_id}", use_container_width=True)

with right:
    if result:
        counts = result["counts"]
        timing = result["timing"]
        assertions = result["assertions"]
        st.markdown(
            f'<p class="tf-hero">{counts["unique_ids"]}<span>UNIQUE IDENTITIES</span></p>',
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        m1.metric("Peak people", counts["peak_people"])
        m2.metric("Detect FPS", timing["detect_fps"])
        m3, m4 = st.columns(2)
        m3.metric("Boxes", counts["detections"])
        m4.metric("A1∧A2∧A3", f"{assertions.get('assertion_pass_rate', 0)}%")
        st.markdown("#### ONLINE ASSERTIONS")
        st.markdown(rings_html(assertions), unsafe_allow_html=True)
        st.markdown("#### OCCUPANCY WAVE")
        occupancy_chart(result.get("occupancy") or [])
        st.markdown("#### IDENTITY ROSTER")
        identities = result.get("identities") or []
        if identities:
            chips = []
            for ident in identities[:24]:
                chips.append(
                    f'<span class="tf-chip"><span class="tf-dot" style="background:{ident["color"]}"></span>'
                    f'ID {int(ident["id"]):02d} · f{ident["first"]}–{ident["last"]}</span>'
                )
            extra = f'<span class="tf-chip">+{len(identities) - 24}</span>' if len(identities) > 24 else ""
            st.markdown("".join(chips) + extra, unsafe_allow_html=True)
        else:
            st.warning("No pedestrians survived the letterbox. Try imgsz 1280 on a street clip.")
        clip = result["clip"]
        cfg = result["config"]
        st.markdown(
            f'<p class="tf-note">{clip["width"]}×{clip["height"]} · {clip["frames"]} frames @ {clip["fps"]} fps · '
            f'{cfg["detector"]} + {cfg["tracker"]} · imgsz {cfg["imgsz"]} · detect {timing["detect_seconds"]}s. '
            f'{result.get("note", "")}</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p class="tf-hero">0<span>UNIQUE IDENTITIES</span></p>',
            unsafe_allow_html=True,
        )
        st.markdown(rings_html({}), unsafe_allow_html=True)
        st.markdown(
            '<p class="tf-note">Assertions are a health signal, not HOTA. '
            "Random clips have no MOT17 ground truth.</p>",
            unsafe_allow_html=True,
        )
