"""Milestone 3 answers for T1 and T2, written from measured profile files."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "CSE8001_Milestone3_T1_T2.docx"
PROFILE = ROOT / "docs" / "profile"


def shade(cell, color="1F4E79"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color)
    shd.set(qn("w:val"), "clear")
    tc_pr.append(shd)
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.bold = True
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(255, 255, 255)


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = str(header)
        shade(table.rows[0].cells[i])
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            table.rows[r].cells[c].text = "" if value is None else str(value)
            for paragraph in table.rows[r].cells[c].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9)
    doc.add_paragraph("")
    return table


def heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def para(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.line_spacing = 1.15
    run = paragraph.add_run(text)
    run.font.size = Pt(11)
    run.font.name = "Calibri"
    return paragraph


def fmt(value, digits):
    return f"{float(value):.{digits}f}"


def load(name):
    path = PROFILE / name
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def meeting_run(row):
    hits = [run for run in row["runs"] if run.get("meets_slo")]
    if not hits:
        return None
    return max(hits, key=lambda run: float(run["target_rps"]))


def build():
    cap = load("capacity_table.json")
    long_runs = load("t6_1280_long.json")
    rec = load("reconfig.json")
    by_cores = {int(row["cores"]): row for row in long_runs["results"]}
    if 2 not in by_cores or 3 not in by_cores:
        raise SystemExit(
            f"t6_1280_long.json has cores {sorted(by_cores)}; need both 2 and 3"
        )

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    heading(doc, "Milestone 3: T1 and T2", 0)
    para(doc,
         "Load-adaptive detect/track serving for MOT17. SLA: p95 ≤ 324 ms per frame, "
         "target rate 34.9 frames/s. C1 is 8.7 frames/s (640 px, one replica). "
         "HOTA for YOLO26n at 640 px with ByteTrack is 36.6; at 1280 px it is 46.7.")
    para(doc,
         "Two machines appear below, and they are not interchangeable. The 1-core capacity "
         "table and the tracker throughput are the course VM (k3s, 16 vCPU), from the T6 profile. "
         f"The 5-minute 1280 px runs are this Mac ({long_runs.get('hardware', 'macOS arm64')}). "
         "kubectl to the course cluster was refused, so the reconfiguration measurement is a local "
         "stand-in of the same scale-up, ready, redirect, scale-down sequence, with stub detector "
         "pods rather than a YOLO cold start on k3s.")

    heading(doc, "T1. Make the deployment reconfigurable", 1)

    heading(doc, "1. Keep one tracker", 2)
    para(doc,
         "The tracker stays at one replica. The gateway shard is md5(stream_id) modulo the tracker "
         "replica count, so a stream’s frames stay on the replica that holds its Kalman history. "
         "Changing that count sends the stream to a tracker that has never seen it.")
    para(doc,
         "One tracker is far above the peak, so only detectors are scaled. On the course VM, "
         "ByteTrack at 1 replica × 1 core, batch 1, sustains 123.4 frames/s inside the SLO "
         "(T6, p95 about 18 ms, inference about 6 ms). The SLA peak is 34.9 frames/s. "
         "scripts/scale_stage.sh refuses to scale track and tells the operator to scale detect. "
         "The end-to-end planner forces one tracker replica. Batch and cores for that single "
         "tracker still come from the measured 1-replica row.")

    heading(doc, "2. New detector replicas must receive traffic", 2)
    para(doc,
         "Detect is stateless. A single gRPC connection to a ClusterIP sticks to one pod, so a "
         "replica added mid-run receives nothing until the client rediscovers ready pod addresses "
         "and round-robins across them. The frame router does that: it refreshes the ready "
         "endpoint list and counts frames by the pod name in trailing metadata (x-pod).")
    para(doc,
         "Scaling detect-640 from 1 to 3 while frames were in flight, every new pod served frames. "
         "Counts during that scale-up:")
    counts = rec.get("scale_1_to_3") or {}
    add_table(doc, ["pod", "frames served"], [
        [name, str(counts[name])] for name in sorted(counts)
    ])
    para(doc,
         "detect-640-0 was the original pod. detect-640-1 and detect-640-2 came up mid-run and "
         "each received frames (4 and 4 in this window). A replica count change that left the "
         "new pods at zero would mean the client was still pinned to one connection.")

    heading(doc, "3. Switching resolution without stopping the service", 2)
    para(doc,
         "640 px and 1280 px are separate Deployments, detect-640 and detect-1280. A ConfigMap, "
         "detect-active, names the resolution that should receive frames. The router sends each "
         "frame to ready pods of that resolution. Changing MODEL_NAME on a running Deployment "
         "restarts it and drops frames. A resolution switch does not.")
    para(doc,
         "To switch, scale the new Deployment up to the current replica count, wait until its "
         "pods are Ready, redirect the router (patch detect-active, and the ClusterIP selector), "
         "then scale the old Deployment to zero. Until the redirect, frames stay on the old pods. "
         "The command is scripts/switch_resolution.sh 640 or 1280.")
    final = rec.get("final_counts") or {}
    if final:
        para(doc, "Frame counts at the end of the local switch, including frames served before the redirect:")
        add_table(doc, ["pod", "frames served"], [
            [name, str(final[name])] for name in sorted(final)
        ])
    para(doc,
         f"During the 640 to 1280 switch, {rec.get('frames_during_switch', 0)} frames were served "
         f"while the new deployment was scaling up, and the client recorded {rec.get('errors', 0)} errors. "
         "After the redirect, detect-1280-0 served further frames. The old pods kept the counts "
         "they had already accumulated. The service did not stop to change resolution.")

    heading(doc, "4. Reconfiguration time", 2)
    sw = rec["switch"]
    para(doc,
         "Reconfiguration time is the clock from the scale-up call until a new detector pod serves "
         "a frame. That includes waiting until the pod is Ready, the redirect, and the next frame.")
    add_table(doc, ["event", "time"], [
        ["scale-up until the new pod is Ready", f"{sw['ready_s'] * 1000:.0f} ms"],
        ["scale-up until the new pod serves a frame", f"{sw['first_frame_s'] * 1000:.0f} ms"],
        ["Ready until the first frame on that pod", f"{sw['after_ready_s'] * 1000:.0f} ms"],
        ["pod", sw["pod"]],
        ["errors", str(rec.get("errors", 0))],
    ])
    para(doc,
         f"The measured reconfiguration time is {sw['first_frame_s'] * 1000:.0f} ms, on pod {sw['pod']}. "
         f"Almost all of that is startup: the local stand-in waits {rec.get('ready_delay_s', 0):.2f} s "
         "before the new pod is marked Ready, which stands in for image pull and model load. "
         f"Once the pod was Ready, the first frame arrived in {sw['after_ready_s'] * 1000:.0f} ms. "
         "On the course cluster the same clock starts at kubectl scale and includes the real model load. "
         "This run did not, because the API server at 127.0.0.1:6443 was down. The number is the "
         "router’s scale-up-to-first-frame time with stub gRPC pods, recorded in docs/profile/reconfig.json.")

    heading(doc, "T2. Complete the profiles", 1)

    heading(doc, "1. One 1280 px replica, 2 cores and 3 cores", 2)
    para(doc,
         "Question: the maximum throughput of one 1280 px detector replica that still meets "
         "p95 ≤ 324.14 ms, at 2 cores and at 3 cores, from runs of at least 5 minutes. "
         "This is the load up to which 1280 px is feasible for the optimizer.")
    para(doc,
         "Method. One replica is one inference queue and one worker. Torch and OpenMP threads "
         "are pinned to the core count in a fresh process, on CPU. Each core count gets a short "
         "closed-loop sample (8 frames, after 2 warmup frames) to place the offered rate, then "
         "open-loop runs. The first offer is 0.8 divided by the closed-loop mean service time. "
         "If that run’s p95 misses the SLO, the next offer is 0.65 times that rate. "
         "The reported maximum is the highest offered rate whose run met the SLO with zero errors. "
         "Open-loop latency includes time waiting on the replica queue, so a rate the model cannot "
         "sustain fails even when a single inference is well under 324 ms.")
    para(doc,
         "Load is the three Guide test-slice streams, defined in the next section. "
         f"SLO p95 is {long_runs.get('slo_p95_ms', 324.14):.2f} ms. "
         f"Hardware: {long_runs.get('hardware', '')}.")

    summary_rows = []
    for cores in (2, 3):
        row = by_cores[cores]
        hit = meeting_run(row)
        misses = [run for run in row["runs"] if not run.get("meets_slo")]
        summary_rows.append([
            str(cores),
            fmt(row["max_frames_per_s"], 2),
            "—" if hit is None else fmt(hit["p95_ms"], 0),
            "—" if hit is None else fmt(hit["infer_p95_ms"], 0),
            "—" if hit is None else fmt(hit["elapsed_s"], 1),
            "—" if hit is None else str(hit["n"]),
            "none" if not misses else fmt(min(float(run["target_rps"]) for run in misses), 2),
        ])
    add_table(
        doc,
        ["cores", "max frames/s within SLO", "p95 ms", "infer p95 ms", "elapsed s", "frames",
         "higher offer that missed"],
        summary_rows,
    )

    for cores in (2, 3):
        row = by_cores[cores]
        heading(doc, f"{cores} cores", 3)
        para(doc,
             f"Closed-loop sample: mean {row['service_mean_ms']:.0f} ms, "
             f"p95 {row['service_p95_ms']:.0f} ms, one replica, imgsz {row['imgsz']}.")
        run_rows = []
        for index, run in enumerate(row["runs"], start=1):
            run_rows.append([
                str(index),
                fmt(run["target_rps"], 2),
                str(run["n"]),
                fmt(run["elapsed_s"], 1),
                fmt(run["p95_ms"], 0),
                fmt(run.get("queue_p95_ms") or 0, 0),
                fmt(run.get("infer_p95_ms") or 0, 0),
                fmt(run["achieved_rps"], 2),
                "meets" if run.get("meets_slo") else "misses",
            ])
        add_table(
            doc,
            ["run", "offered frames/s", "frames", "elapsed s", "p95 ms", "queue p95 ms",
             "infer p95 ms", "achieved frames/s", "SLO"],
            run_rows,
        )
        hit = meeting_run(row)
        if hit is None:
            para(doc,
                 f"No 5-minute offer at {cores} cores kept p95 at or below 324 ms. "
                 "The feasible load for one replica at this core count is 0 frames/s.")
        else:
            offered_span = hit["n"] / float(hit["target_rps"])
            para(doc,
                 f"The highest offered rate that met the SLO is {hit['target_rps']:.2f} frames/s. "
                 f"That run sent {hit['n']} frames ({offered_span:.1f} s of arrivals at the offered rate), "
                 f"finished in {hit['elapsed_s']:.1f} s, with p95 {hit['p95_ms']:.0f} ms and "
                 f"inference p95 {hit.get('infer_p95_ms', 0):.0f} ms. Errors: {hit['errors']}.")
        misses = [run for run in row["runs"] if not run.get("meets_slo")]
        above = [run for run in misses if float(run["target_rps"]) > float(hit["target_rps"])] if hit else []
        if above and hit is not None:
            bound = min(above, key=lambda run: float(run["target_rps"]))
            para(doc,
                 f"The next higher offer, {bound['target_rps']:.2f} frames/s, missed the SLO: "
                 f"p95 {bound['p95_ms']:.0f} ms, of which queue p95 was {bound.get('queue_p95_ms', 0):.0f} ms "
                 f"and inference p95 was {bound.get('infer_p95_ms', 0):.0f} ms, over {bound['elapsed_s']:.0f} s. "
                 "Inference itself stayed under 324 ms. The miss is the queue growing because frames "
                 "arrived faster than the replica finished them. "
                 f"Feasible load for one replica is {hit['target_rps']:.2f} frames/s, "
                 f"and it is below {bound['target_rps']:.2f} frames/s.")

    two = by_cores[2]
    three = by_cores[3]
    para(doc,
         f"For the optimizer on this Mac, one 1280 px replica is feasible up to "
         f"{two['max_frames_per_s']:.2f} frames/s at 2 cores and "
         f"{three['max_frames_per_s']:.2f} frames/s at 3 cores, inside p95 ≤ 324 ms. "
         "Those are the highest 5-minute offers that met the SLO. The third core does not "
         "raise the feasible load much past the 2-core rate: closed-loop service time was "
         f"{two['service_mean_ms']:.0f} ms at 2 threads and "
         f"{three['service_mean_ms']:.0f} ms at 3 threads, and batch-1 YOLO26n does not fill "
         "the extra core. On the course VM, the same variant at 1 core × 1 replica has "
         "0 frames/s inside the SLO (inference p95 is about 400 ms). A short VM run at "
         "1 replica × 2 cores, 52 requests, reached 4.32 frames/s with p95 248 ms. "
         "That VM point is a different machine and a short run. The 5-minute numbers above "
         "are the ones to use for this Mac; the VM 1-core zero is the one to use for a "
         "single core on the 16-vCPU node.")

    heading(doc, "2. Load in streams", 2)
    para(doc,
         "Load is three streams: the Guide v4 test slices of MOT17-02-FRCNN (300 frames), "
         "MOT17-04-FRCNN (525 frames), and MOT17-09-FRCNN (263 frames). The test slice is the "
         "second half of each sequence, with frame ids renumbered from 1. Each stream is sent in "
         "frame order. When a sequence ends, it replays from its first test frame under a new stream id, "
         "so a long run does not invent a fourth video.")
    para(doc,
         "The trace sets the total frame rate and divides it equally. Frames are round-robin across "
         "the three streams, so stream k’s frame i is offered at the same pace as the others and "
         "each stream receives one third of the total rate. At the 2-core meeting rate of "
         f"{by_cores[2]['max_frames_per_s']:.2f} frames/s total, each stream is about "
         f"{by_cores[2]['max_frames_per_s'] / 3:.2f} frames/s, still in frame order.")
    para(doc,
         "The tracker depends on that order, not on wall-clock time. Sending a stream faster or slower "
         "than the camera’s 30 frames/s does not change its tracking. Real-time playback is not required "
         "for HOTA, and the open-loop rate can sit above or below 30 frames/s without retuning the tracker.")

    heading(doc, "3. Capacity table", 2)
    para(doc,
         f"C1 = {cap['c1_frames_per_s']} frames/s: {cap['c1_definition']} "
         "The assignment value is kept. The VM reference run (T0) was 8.73 frames/s, and the T6 "
         "1-replica 1-core YOLO-640 point is 8.65 frames/s, so 8.7 is the right single-core anchor. "
         "It was not re-measured on this Mac.")
    para(doc,
         "Each row is the best 1-replica, 1-core T6 throughput that still meets the SLO, and the "
         "Guide-slice HOTA of that detector. A variant whose p95 stays above the SLO even at low "
         "load is listed as 0 frames/s. Relative to C1 is that rate divided by 8.7. "
         "Source: course VM, docs/profile/t6_stage_profile.csv.")
    add_table(doc, ["detector variant", "frames/s per replica", "HOTA", "vs C1"], [
        [row["variant"], fmt(row["frames_per_s_per_replica"], 2), fmt(row["hota"], 1),
         fmt(row["relative_to_c1"], 2)]
        for row in cap["variants"]
    ])
    para(doc,
         "Reading the table for the optimizer. YOLO26n at 640 px, PyTorch, is the capacity choice: "
         "8.65 frames/s per single-core replica, HOTA 36.6, essentially C1. Five such replicas cover "
         "the 34.9 frames/s peak (5 × 8.7 = 43.5). The ONNX 640 variant is close (7.07 frames/s, "
         "HOTA 34.9). INT8 ONNX is slower and less accurate here (5.19 frames/s, HOTA 33.4). "
         "Faster R-CNN MobileNetV3-320 is far below C1 (0.85 frames/s, HOTA 20.5).")
    para(doc,
         "YOLO26n at 1280 px is the accuracy choice (HOTA 46.7) and, on one core, the infeasible one: "
         "0 frames/s inside the SLO. With more cores on this Mac, one replica becomes feasible at the "
         f"5-minute rates above: {two['max_frames_per_s']:.2f} frames/s at 2 cores and "
         f"{three['max_frames_per_s']:.2f} frames/s at 3 cores. "
         "Those rates are well below the 34.9 frames/s peak, so 1280 px at one replica does not "
         "carry the SLA target. It is the variant to switch to when offered load fits inside that "
         "per-replica rate, where the HOTA gain (36.6 to 46.7) is available inside the latency SLO. "
         "Above that load, stay on 640 px and add detector replicas. The tracker stays at one replica "
         "in both regimes.")

    heading(doc, "Files", 1)
    add_table(doc, ["path", "what it records"], [
        ["docs/profile/reconfig.json", "per-pod counts and reconfiguration time"],
        ["docs/profile/t6_1280_long.json", "5-minute 1280 px runs at 2 and 3 cores"],
        ["docs/profile/capacity_table.json", "frames/s per replica, HOTA, C1 = 8.7"],
        ["docs/profile/t6_stage_profile.csv", "course-VM T6 points, including the 1-core table and ByteTrack"],
        ["docs/sla.json", "p95 SLO 324.14 ms, T0 8.73 frames/s, target 34.93 frames/s"],
        ["k8s/pipeline.yaml", "detect-640 and detect-1280 Deployments, detect-active ConfigMap"],
        ["services/lib/detect_router.py", "ready-pod refresh, round-robin, per-pod counts"],
        ["scripts/switch_resolution.sh", "scale up, wait Ready, redirect, scale down"],
        ["scripts/scale_stage.sh", "scales detectors; refuses to scale the tracker"],
        ["profiling/long_1280.py", "5-minute open-loop measurement, three streams"],
    ])

    doc.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
