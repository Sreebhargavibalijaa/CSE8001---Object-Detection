"""Two-page Milestone 3 results for T1 and T2."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "CSE8001_Milestone3_Results_2page.docx"


def shade(cell):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "1F4E79")
    shd.set(qn("w:val"), "clear")
    tc_pr.append(shd)
    for paragraph in cell.paragraphs:
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        for run in paragraph.runs:
            run.bold = True
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.font.name = "Calibri"


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.autofit = True
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = str(header)
        shade(table.rows[0].cells[i])
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = table.rows[r].cells[c]
            cell.text = "" if value is None else str(value)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.size = Pt(9)
                    run.font.name = "Calibri"
    return table


def para(doc, text, *, size=11, bold=False, space_after=4, space_before=0):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.space_before = Pt(space_before)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    run = paragraph.add_run(text)
    run.font.size = Pt(size)
    run.font.name = "Calibri"
    run.bold = bold
    return paragraph


def heading(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(8)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    run = paragraph.add_run(text)
    run.bold = True
    run.font.size = Pt(13)
    run.font.name = "Calibri"
    run.font.color.rgb = RGBColor(31, 78, 121)
    return paragraph


def build():
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.6)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)
        section.page_width = Inches(8.5)
        section.page_height = Inches(11)
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.paragraph_format.space_after = Pt(4)

    para(doc, "Milestone 3 results: T1 and T2", size=16, bold=True, space_after=2)
    para(doc,
         "SLA: p95 ≤ 324 ms per frame, target 34.9 frames/s. C1 = 8.7 frames/s "
         "(640 px, one replica). YOLO26n + ByteTrack HOTA is 36.6 at 640 px and 46.7 at 1280 px. "
         "The 1-core table and the tracker rate are the course VM (k3s, 16 vCPU). "
         "The 5-minute 1280 px runs are this Mac (macOS 26.4, arm64). "
         "The cluster API was down, so reconfiguration was measured with the same "
         "scale-up, ready, redirect, scale-down sequence on local stub pods.",
         size=10.5, space_after=2)

    heading(doc, "T1. Reconfigurable deployment")
    para(doc, "1. One tracker.", size=11, bold=True, space_after=1)
    para(doc,
         "The tracker stays at one replica. Frames are routed by md5(stream_id) modulo the replica count, "
         "so a stream stays on the replica that holds its Kalman history. Changing the count sends that "
         "stream to a tracker that has never seen it. ByteTrack at 1 replica × 1 core, batch 1, sustains "
         "123.4 frames/s inside the SLO on the VM (p95 about 18 ms). The peak is 34.9 frames/s, so only "
         "detectors are scaled. scripts/scale_stage.sh refuses to scale track.",
         size=10.5)

    para(doc, "2. New detector replicas receive traffic.", size=11, bold=True, space_after=1, space_before=2)
    para(doc,
         "A single gRPC connection to a ClusterIP sticks to one pod. The frame router refreshes ready "
         "pod addresses and round-robins, and counts frames by the x-pod trailing metadata. "
         "Scaling detect-640 from 1 to 3 while frames were in flight:",
         size=10.5, space_after=2)
    add_table(doc, ["pod", "frames during the 1 → 3 scale"], [
        ["detect-640-0 (already running)", "28"],
        ["detect-640-1 (added mid-run)", "4"],
        ["detect-640-2 (added mid-run)", "4"],
    ])
    para(doc, "", size=6, space_after=0)

    para(doc, "3. Resolution switch does not stop the service.", size=11, bold=True, space_after=1, space_before=2)
    para(doc,
         "640 px and 1280 px are separate Deployments, detect-640 and detect-1280. ConfigMap detect-active "
         "names the resolution that receives frames. To switch: scale the new Deployment up, wait until "
         "it is Ready, redirect the router, then scale the old Deployment to zero. "
         "Until the redirect, frames stay on the old pods. The command is scripts/switch_resolution.sh. "
         "During the 640 → 1280 switch, 18 frames were served while 1280 was scaling up, and the client "
         "recorded 0 errors. Counts at the end of that run, including frames from before the redirect:",
         size=10.5, space_after=2)
    add_table(doc, ["pod", "frames"], [
        ["detect-640-0", "34"],
        ["detect-640-1", "10"],
        ["detect-640-2", "9"],
        ["detect-1280-0", "13"],
    ])
    para(doc, "", size=6, space_after=0)

    para(doc, "4. Reconfiguration time.", size=11, bold=True, space_after=1, space_before=2)
    para(doc,
         "Reconfiguration time is the clock from the scale-up call until a new detector pod serves a frame.",
         size=10.5, space_after=2)
    add_table(doc, ["event", "time"], [
        ["scale-up until detect-1280-0 is Ready", "502 ms"],
        ["scale-up until that pod serves a frame", "503 ms"],
        ["Ready until the first frame", "1 ms"],
        ["errors", "0"],
    ])
    para(doc,
         "The measured reconfiguration time is 503 ms. Almost all of it is the 0.45 s stand-in for pod "
         "startup. On the course cluster the same clock starts at kubectl scale and includes model load.",
         size=10.5, space_before=3)

    heading(doc, "T2. Profiles")
    para(doc, "1. One 1280 px replica, 2 cores and 3 cores.", size=11, bold=True, space_after=1)
    para(doc,
         "Open-loop load, one inference worker, torch threads pinned to the core count, CPU. "
         "Each row is the highest offered rate whose run of at least 5 minutes kept p95 ≤ 324 ms "
         "with zero errors. A higher offer missed because the queue grew; inference itself stayed under 324 ms.",
         size=10.5, space_after=2)
    add_table(doc,
              ["cores", "frames/s within SLO", "p95", "infer p95", "run", "next offer that missed"],
              [
                  ["2", "7.17", "117 ms", "108 ms", "2150 frames, 300 s", "11.03 frames/s"],
                  ["3", "7.00", "91 ms", "89 ms", "2101 frames, 300 s", "7.90 frames/s"],
              ])
    para(doc,
         "2 cores. Closed-loop mean 73 ms. An offer of 11.03 frames/s ran 383 s and missed: p95 79 s, "
         "almost all queue, inference p95 133 ms. The offer of 7.17 frames/s met the SLO: 2150 frames, "
         "300 s of arrivals, p95 117 ms, queue p95 21 ms, inference p95 108 ms, 0 errors.",
         size=10.5, space_before=3)
    para(doc,
         "3 cores. Torch was pinned to 3 threads. Offers of 12.15 and 7.90 frames/s missed because the "
         "queue grew (p95 122 s and 26 s) while inference p95 stayed at 136 ms and 193 ms. "
         "6.20 frames/s met (p95 100 ms, 300 s). 7.00 frames/s also met and is the highest: "
         "2101 frames, 300 s, p95 91 ms, queue p95 0 ms, inference p95 89 ms, 0 errors.",
         size=10.5)
    para(doc,
         "On this Mac, 1280 px is feasible up to 7.17 frames/s per replica at 2 cores and 7.00 at 3 cores. "
         "The third core does not raise that much (closed-loop 73 ms at 2 threads, 66 ms at 3). "
         "On the VM, 1 core is 0 frames/s inside the SLO. A short VM run at 2 cores, 52 requests, "
         "was 4.32 frames/s with p95 248 ms; that is a different machine. "
         "One 1280 px replica does not carry the 34.9 frames/s peak.",
         size=10.5)

    para(doc, "2. Load in streams.", size=11, bold=True, space_after=1, space_before=2)
    para(doc,
         "Load is three streams: the Guide test slices MOT17-02-FRCNN (300 frames), MOT17-04-FRCNN "
         "(525 frames), and MOT17-09-FRCNN (263 frames), each sent in frame order. The trace sets the "
         "total frame rate and splits it equally, round-robin, so each stream gets one third. "
         "At 7.17 frames/s total, each stream is about 2.39 frames/s. The tracker uses frame order, "
         "not wall-clock time, so faster or slower than 30 frames/s does not change tracking.",
         size=10.5)

    para(doc, "3. Capacity table. C1 = 8.7 frames/s.", size=11, bold=True, space_after=1, space_before=2)
    para(doc,
         "Best 1-replica, 1-core course-VM throughput that still meets the SLO, and Guide-slice HOTA. "
         "A variant that misses the SLO even at low load is 0 frames/s. vs C1 is that rate divided by 8.7. "
         "C1 is the assignment value (VM T0 was 8.73; the T6 YOLO-640 point is 8.65). It was not re-measured here.",
         size=10.5, space_after=2)
    add_table(doc, ["detector", "frames/s per replica", "HOTA", "vs C1"], [
        ["yolo26n-pt-imgsz640", "8.65", "36.6", "0.99"],
        ["yolo26n-onnx-imgsz640", "7.07", "34.9", "0.81"],
        ["yolo26n-onnx-int8-imgsz640", "5.19", "33.4", "0.60"],
        ["fasterrcnn-mv3-320", "0.85", "20.5", "0.10"],
        ["yolo26n-pt-imgsz1280", "0.00", "46.7", "0.00"],
    ])
    para(doc,
         "640 px PyTorch is the capacity choice: about one C1 per replica, so five replicas cover the "
         "34.9 frames/s peak. 1280 px is the accuracy choice (HOTA 46.7) and is feasible only while "
         "offered load stays near 7 frames/s per replica at 2 or 3 cores. Above that, stay on 640 px and "
         "add detector replicas. The tracker stays at one replica in both cases.",
         size=10.5, space_before=3)

    doc.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
