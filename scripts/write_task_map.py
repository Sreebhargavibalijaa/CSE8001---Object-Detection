"""Write a Milestone 2 T0–T7 map with GitHub links for every deliverable."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "CSE8001_Milestone2_Task_Map_with_GitHub.docx"
REPO = "https://github.com/Sreebhargavibalijaa/CSE8001---Object-Detection"


def blob(path: str) -> str:
    return f"{REPO}/blob/main/{quote(path, safe='/-_.()')}"


def tree(path: str) -> str:
    return f"{REPO}/tree/main/{quote(path, safe='/-_.()')}"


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


def add_hyperlink(paragraph, text, url):
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    r_pr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    r_pr.append(underline)
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "20")
    r_pr.append(size)
    new_run.append(r_pr)
    text_elem = OxmlElement("w:t")
    text_elem.set(qn("xml:space"), "preserve")
    text_elem.text = text
    new_run.append(text_elem)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def para(doc, text, size=11):
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.font.size = Pt(size)
    return paragraph


def para_link(doc, before, label, url, after=""):
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(before)
    run.font.size = Pt(11)
    add_hyperlink(paragraph, label, url)
    if after:
        run2 = paragraph.add_run(after)
        run2.font.size = Pt(11)
    return paragraph


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = str(header)
        shade(table.rows[0].cells[i])
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = table.rows[r].cells[c]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            if isinstance(value, tuple):
                label, url = value
                add_hyperlink(paragraph, label, url)
            else:
                run = paragraph.add_run("" if value is None else str(value))
                run.font.size = Pt(9)
    doc.add_paragraph("")
    return table


def links_table(doc, rows):
    formatted = []
    for label, url in rows:
        formatted.append([(label, url), url])
    add_table(doc, ["file in repo (click)", "GitHub URL"], formatted)


def build():
    doc = Document()
    section = doc.sections[0]
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("CSE 8001 Milestone 2 — T0–T7 task map")
    run.bold = True
    run.font.size = Pt(20)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("MOT17 detect → track → evaluate  ·  every requirement linked to GitHub")
    r.font.size = Pt(12)

    para(doc, "This document is the Milestone 2 spec mapped onto what this team actually shipped. "
         "Each task lists the guide requirement, what we implemented, the measured numbers, and the "
         "exact GitHub files. Full tables, plots, and theory are in the results Word file.")

    para_link(doc, "Team repository: ", REPO, REPO)
    para_link(
        doc,
        "Full results report (T0–T7 numbers, tables, plots): ",
        "CSE8001_Milestone2_All_Results.docx",
        blob("CSE8001_Milestone2_All_Results.docx"),
    )

    doc.add_heading("Learning goals — answers from our measurements", 1)
    add_table(doc, ["question", "answer"], [
        ["Which stage is the bottleneck, and why?",
         "Detect. YOLO inference + queueing is tens of ms; ByteTrack/OC-SORT is a few ms. "
         "At 4×T0 the queue explodes unless detect is scaled."],
        ["How do variant, batch, and replicas trade off?",
         "imgsz=1280 raises HOTA (~36.6 → 46.7) and cuts per-replica SLO throughput (~34 → ~8 frames/s). "
         "Batch 4/8 helps detect a little; replicas raise throughput, not HOTA. Cost = replicas × cores."],
        ["Which configs meet the SLA, and which is best?",
         "SLA is p95 ≤ 127.4 ms at 153.6 frames/s. No 1–4 replica live point meets that rate. "
         "Deploy rec: YOLO-640 + ByteTrack, 5 detect replicas × 1 core, cost 6, HOTA 36.6."],
        ["Does an earlier-stage model change the best later-stage choice?",
         "Barely. ByteTrack vs OC-SORT is ~1 HOTA. Gold-input HOTA 97.3 vs YOLO pipeline 47.0 "
         "shows almost all error is the detector, not the tracker."],
    ])

    # --- T0 ---
    doc.add_heading("T0. Close Milestone 1 gaps", 1)
    para(doc, "Guide: if Milestone 1 was missing a written report, Dockerfile, assertions, or a "
         "repository link, fix them here. A Milestone 1 fail becomes a pass if those are complete.")
    para(doc, "Done. Milestone 1 pipeline, 7-sequence sweep, motion assertion, Dockerfile, and "
         "written results are in this repo. Milestone 2 adds the Guide v4 harness, serving, and profiling.")
    links_table(doc, [
        ("README.md", blob("README.md")),
        ("Dockerfile (M1 7-sequence image)", blob("Dockerfile")),
        ("detect.py", blob("mot_pipeline (Object_Detection + Tracking)/detect.py")),
        ("track.py", blob("mot_pipeline (Object_Detection + Tracking)/track.py")),
        ("evaluate.py (assertions + TrackEval)", blob("mot_pipeline (Object_Detection + Tracking)/evaluate.py")),
        ("7-sequence REPORT.md", blob("mot_pipeline (Object_Detection + Tracking)/results/REPORT.md")),
        ("Milestone 1 report PDF", blob("milestone1_report.pdf")),
    ])

    # --- T1 ---
    doc.add_heading("T1. Fix the evaluation harness (20 points)", 1)
    para(doc, "Guide: build the exact development and test slices; save IDs and dataset version; "
         "tune only on development; report only on test; implement the primary metric, other required "
         "metrics, the baseline, and required assertions; report M1 configs as HOTA and assertion pass "
         "rate; say whether they rank the same; if M1 accuracy differed, report both.")
    para(doc, "Done. Slices are MOT17-02/04/09-FRCNN half-length splits (dev 1087 frames, test 1088, "
         "IDs renumbered from 1). Primary metric is TrackEval HOTA (combined). Also MOTA, IDF1, IDSW, "
         "detector P/R at IoU 0.5. Baseline = public FRCNN detections + ByteTrack (HOTA 50.1). "
         "Gold-input = GT pedestrian boxes + ByteTrack (HOTA 97.3). Assertions A1 motion, A2 aspect, "
         "A3 count (frame passes iff A1∧A2∧A3). Extra A4: box overlaps the image. "
         "Assertion pass rate does NOT track HOTA (Spearman ρ ≈ −0.89): A2 punishes high-recall squat boxes. "
         "M1 used all 7 videos and a different motion threshold; both definitions are in the results doc.")
    links_table(doc, [
        ("slice IDs + file hashes", blob("eval_slices/manifest.json")),
        ("dataset version / split rule", blob("eval_slices/DATASET_VERSION.txt")),
        ("slice builder", blob("mot_pipeline (Object_Detection + Tracking)/build_slices.py")),
        ("harness", blob("mot_pipeline (Object_Detection + Tracking)/eval_harness.py")),
        ("assertions A1–A4", blob("mot_pipeline (Object_Detection + Tracking)/evaluate.py")),
        ("test-slice combined CSV", blob("mot_pipeline (Object_Detection + Tracking)/results/guide_eval/test_summary.csv")),
        ("test-slice JSON", blob("mot_pipeline (Object_Detection + Tracking)/results/guide_eval/test_report.json")),
        ("per-sequence test CSV", blob("mot_pipeline (Object_Detection + Tracking)/results/guide_eval/test_per_sequence.csv")),
        ("M1 7-seq summary", blob("mot_pipeline (Object_Detection + Tracking)/results/summary.csv")),
        ("dev/test slice folders", tree("eval_slices")),
    ])

    # --- T2 ---
    doc.add_heading("T2. Create model variants", 1)
    para(doc, "Guide: at least four variants per scalable stage (detect and track). Families/sizes, "
         "ONNX/INT8 (no TensorRT on CPU), input knobs (resolution, frame skip). Store in MinIO with "
         "name, version, source, size, offline accuracy on the test slice.")
    para(doc, "Done. MinIO bucket mot17-models (S3 :19000, console :19001). Five detect + four track "
         "variants. Serving uses MODEL_NAME — no image rebuild. Registry HOTA was scored on "
         "MOT17-02-DPM frames 1–100 (recorded before the Guide v4 slice); comparable HOTA is the "
         "Guide test-slice table in T1 / the results doc.")
    add_table(doc, ["stage", "variant", "kind"], [
        ["detect", "yolo26n-pt-imgsz640", "default family"],
        ["detect", "yolo26n-pt-imgsz1280", "input resolution"],
        ["detect", "yolo26n-pt-imgsz640-skip2", "frame skip"],
        ["detect", "yolo26n-onnx-imgsz640", "ONNX Runtime graph opt"],
        ["detect", "yolo26n-onnx-int8-imgsz640", "ORT dynamic INT8"],
        ["track", "bytetrack", "default thresholds"],
        ["track", "bytetrack-low", "lower association thresh"],
        ["track", "bytetrack-long", "track_buffer=90"],
        ["track", "ocsort", "different tracker family"],
    ])
    links_table(doc, [
        ("MinIO compose", blob("docker-compose.yml")),
        ("register + upload + score", blob("mot_pipeline (Object_Detection + Tracking)/register_variants.py")),
        ("catalog (name, version, source, size, HOTA)", blob("mot_pipeline (Object_Detection + Tracking)/registry/catalog.json")),
        ("registry client", blob("mot_pipeline (Object_Detection + Tracking)/registry.py")),
        ("variant loader used by servers", blob("services/lib/variant.py")),
    ])

    # --- T3 ---
    doc.add_heading("T3. Serve each stage as a separate service", 1)
    para(doc, "Guide: containerize each stage; connect with gRPC. Each service must load its variant "
         "from the registry via env/config (no rebuild); support configurable batch size (queue up to "
         "max batch or timeout); expose Prometheus /metrics with request count, latency histogram, "
         "queue length, current batch size, assertion pass/fail. Video: tracker is stateful — frames "
         "of one stream must hit the same instance in order. Explain routing.")
    para(doc, "Done. Detect, track, and evaluate are separate gRPC servers. Image mot17-serve:local "
         "with a different command per stage (plus per-stage Dockerfiles). MODEL_NAME / MODEL_VERSION "
         "select MinIO artifacts. RequestBatcher uses BATCH_SIZE and BATCH_TIMEOUT. "
         "/metrics on :8080: mot_requests_total, mot_request_latency_seconds, mot_queue_length, "
         "mot_batch_size, mot_assertion_total{result=pass|fail}.")
    para(doc, "Tracker routing: detect is a Deployment (stateless). Track is a StatefulSet. The gateway "
         "hashes md5(stream_id) % TRACKER_REPLICAS onto track-{shard}.track.mot17.svc.cluster.local:50051. "
         "A live run printed MOT17-02-DPM → track-0 (shard 0/1). Inside a batched Track RPC, frames are "
         "re-sorted by (stream_id, frame_id). Keep one tracker: changing the replica count "
         "sends streams to a tracker without their history, and one tracker is far above peak, "
         "so scale only detectors.")
    links_table(doc, [
        ("gRPC proto", blob("services/proto/mot.proto")),
        ("detect server", blob("services/detect/server.py")),
        ("track server", blob("services/track/server.py")),
        ("evaluate server", blob("services/evaluate/server.py")),
        ("sticky stream_id routing", blob("services/lib/routing.py")),
        ("batcher", blob("services/lib/batcher.py")),
        ("Prometheus metrics", blob("services/lib/metrics.py")),
        ("shared stage image Dockerfile", blob("services/Dockerfile")),
        ("detect Dockerfile", blob("services/detect/Dockerfile")),
        ("track Dockerfile", blob("services/track/Dockerfile")),
        ("evaluate Dockerfile", blob("services/evaluate/Dockerfile")),
        ("gateway / live pipeline", blob("services/gateway/run_pipeline.py")),
    ])

    # --- T4 ---
    doc.add_heading("T4. Deploy on Kubernetes with monitoring", 1)
    para(doc, "Guide: deploy on k8s (k3s/kind/minikube fine). One Deployment per stage with CPU and "
         "memory requests and limits. Scaling must be scripted (API or kubectl scale), not manual. "
         "Prometheus + Grafana: per stage p50/p95/p99 latency, throughput, queue, CPU, assertion pass rate.")
    para(doc, "Done on Docker Desktop Kubernetes v1.36.1, namespace mot17 (local cluster; same role as "
         "kind/minikube). Detect/evaluate/gateway are Deployments; track is a StatefulSet (sticky DNS). "
         "Every workload has explicit CPU/memory requests and limits. Scale with "
         "./scripts/scale_stage.sh detect 2 (kubectl scale + rollout status). The tracker stays at "
         "1 replica; scale_stage.sh refuses to change it. Grafana dashboard uid mot17-pipeline.")
    links_table(doc, [
        ("pipeline manifests", blob("k8s/pipeline.yaml")),
        ("Prometheus + Grafana", blob("k8s/monitoring.yaml")),
        ("Grafana dashboard JSON", blob("k8s/grafana-dashboard.json")),
        ("scripted scale", blob("scripts/scale_stage.sh")),
        ("deploy entry point", blob("scripts/deploy.sh")),
        ("live k8s scrape (not the SLA)", blob("docs/live_metrics.json")),
    ])

    # --- T5 ---
    doc.add_heading("T5. Load generator and SLA  (with T2–T4: 30 points)", 1)
    para(doc, "Guide: open-loop load generator (does not wait for earlier replies). Requests from the "
         "labeled load pool so accuracy can be measured under load. Calibrate SLA as p95 latency plus "
         "a target rate that requires more than one replica.")
    para(doc, "Done. loadgen/open_loop.py schedules request i at t0 + i/rate. Pool = Guide test slice "
         "eval_slices/MOT17_test (02/04/09-FRCNN second halves). Reference = YOLO-640 + ByteTrack, "
         "batch 1, 1 replica × 1 CPU core, 48 frames.")
    add_table(doc, ["SLA term", "value"], [
        ["L0 p95 (low load)", "63.7 ms / frame"],
        ["SLO = 2 × L0", "127.4 ms / frame"],
        ["T0 = max rate with p95 ≤ SLO", "38.4 frames/s"],
        ["SLA target rate = 4 × T0", "153.6 frames/s"],
        ["Why 4 × T0", "one 1-core replica cannot meet it; scaling is required"],
    ])
    links_table(doc, [
        ("open-loop generator", blob("loadgen/open_loop.py")),
        ("labeled load pool", blob("loadgen/pool.py")),
        ("SLA calibration", blob("profiling/calibrate.py")),
        ("calibrated SLA JSON", blob("docs/sla.json")),
        ("loadgen Dockerfile", blob("loadgen/Dockerfile")),
    ])

    # --- T6 ---
    doc.add_heading("T6. Profile each stage (tables/plots: 20 points with T7)", 1)
    para(doc, "Guide: ≥4 variants × ≥4 resource configs × batch {1,4,8}. Cost = replicas × cores. "
         "Columns: stage, variant, batch, replicas, cores/replica, cost, p50/p95/p99, max throughput "
         "meeting SLO, accuracy. CPU-only with explicit cores/replica. Cache upstream when profiling "
         "downstream. Accuracy must not change with replica count. Break latency into queue / infer / "
         "serdes. Name the bottleneck.")
    para(doc, "Done. 96 rows. Bottleneck = detect (infer + queue). Tracker is a few ms. Accuracy is "
         "constant across replica counts for a given variant. YOLO-640 batch-1 max SLO throughput "
         "≈ 34 frames/s per replica, so ~5 detect replicas are needed for 153.6 frames/s.")
    links_table(doc, [
        ("T6 sweep", blob("profiling/profile_stages.py")),
        ("T6 table CSV (96 rows)", blob("docs/profile/t6_stage_profile.csv")),
        ("T6 table JSON", blob("docs/profile/t6_stage_profile.json")),
        ("accuracy vs p95 (required plot)", blob("docs/plots/t6_accuracy_vs_p95.png")),
        ("accuracy vs max SLO throughput (required plot)", blob("docs/plots/t6_accuracy_vs_throughput.png")),
        ("per-variant accuracy vs p95", blob("docs/plots/t6_variant_accuracy_vs_p95.png")),
        ("plot generator", blob("profiling/plots.py")),
    ])

    # --- T7 ---
    doc.add_heading("T7. End-to-end configurations", 1)
    para(doc, "Guide: run e2e configs on the test slice; gold-input ablation; plot cost vs accuracy, "
         "mark SLA, draw Pareto; say whether multiple configs meet the SLA, what “optimal” means, "
         "whether it depends on load, and whether upstream choice changes the best downstream choice.")
    para(doc, "Done. 38 T7 rows: cached detect×track HOTA, live detect+track at the SLA target on "
         "cost-2 and cost-3 topologies, gold-input ablation.")
    add_table(doc, ["finding", "number"], [
        ["Gold-input HOTA (GT boxes → tracker)", "97.3 — tracker/association ceiling"],
        ["Best YOLO pipeline HOTA", "47.0 (YOLO-1280 + OC-SORT)"],
        ["Public FRCNN + ByteTrack baseline", "50.1 (not a served detector)"],
        ["Live 1–4 replica points at 153.6 frames/s", "0 meet the SLA (queueing)"],
        ["Deploy at SLA target", "YOLO-640 + ByteTrack, 5×1 detect, cost 6, HOTA 36.6"],
        ["If load is only T0 (~38 frames/s)", "YOLO-1280 + OC-SORT, cost 2, HOTA 47.0"],
        ["Does upstream change best downstream?", "No meaningful change. Tracker gap ~1 HOTA vs detector gap ~10 HOTA"],
    ])
    para(doc, "Optimal is not a single point: at 4×T0 you must pick the fast detector and scale it; "
         "at low load you pick YOLO-1280 for HOTA. ByteTrack vs OC-SORT does not flip the ranking.")
    links_table(doc, [
        ("T7 e2e + gold ablation", blob("profiling/profile_e2e.py")),
        ("T7 table CSV (38 rows)", blob("docs/profile/t7_e2e.csv")),
        ("T7 table JSON", blob("docs/profile/t7_e2e.json")),
        ("cost–accuracy Pareto (required plot)", blob("docs/plots/t7_cost_accuracy_pareto.png")),
    ])

    # --- Deliverables ---
    doc.add_heading("Deliverables checklist", 1)
    add_table(doc, ["required", "where in GitHub"], [
        ["Dockerfile per stage service",
         ( "services/detect, track, evaluate Dockerfiles", tree("services") )],
        ["Kubernetes manifests", ( "k8s/pipeline.yaml", blob("k8s/pipeline.yaml") )],
        ["Prometheus config", ( "k8s/monitoring.yaml", blob("k8s/monitoring.yaml") )],
        ["Grafana dashboard JSON", ( "k8s/grafana-dashboard.json", blob("k8s/grafana-dashboard.json") )],
        ["Load generator", ( "loadgen/open_loop.py", blob("loadgen/open_loop.py") )],
        ["Single entry point (make profile)", ( "Makefile + run_profile.sh", blob("run_profile.sh") )],
        ["Accuracy vs p95 plot", ( "docs/plots/t6_accuracy_vs_p95.png", blob("docs/plots/t6_accuracy_vs_p95.png") )],
        ["Accuracy vs max throughput plot", ( "docs/plots/t6_accuracy_vs_throughput.png", blob("docs/plots/t6_accuracy_vs_throughput.png") )],
        ["E2E cost–accuracy Pareto", ( "docs/plots/t7_cost_accuracy_pareto.png", blob("docs/plots/t7_cost_accuracy_pareto.png") )],
        ["T6 profiling table", ( "docs/profile/t6_stage_profile.csv", blob("docs/profile/t6_stage_profile.csv") )],
        ["T7 configuration table", ( "docs/profile/t7_e2e.csv", blob("docs/profile/t7_e2e.csv") )],
        ["Report covering T0–T7", ( "CSE8001_Milestone2_All_Results.docx", blob("CSE8001_Milestone2_All_Results.docx") )],
        ["This task map with GitHub links", ( "CSE8001_Milestone2_Task_Map_with_GitHub.docx", blob("CSE8001_Milestone2_Task_Map_with_GitHub.docx") )],
    ])
    para(doc, "Regenerate every T5–T7 table, plot, and Word report: make profile")

    doc.add_heading("Deploy at the SLA target rate", 1)
    para(doc, "p95 ≤ 127 ms at 153.6 frames/s. Detect yolo26n-pt-imgsz640, 5 replicas × 1 CPU core, "
         "batch 1. Track ByteTrack, 1 replica × 1 core. Cost 6 replica-cores. Guide-slice HOTA 36.6. "
         "Scale only detectors with ./scripts/scale_stage.sh detect 5. The tracker stays at one replica: "
         "frames are routed by md5(stream_id) % replicas, and one tracker is far above the peak. "
         "Change variant without rebuild: kubectl -n mot17 set env deployment/detect MODEL_NAME=...")

    doc.add_heading("Grading map", 1)
    add_table(doc, ["points", "task", "status"], [
        ["20", "T1 harness + assertions", "Done — slices, HOTA, baseline 50.1, gold 97.3, A1–A4"],
        ["30", "T2–T5 variants, gRPC, k8s, monitoring, loadgen/SLA", "Done — MinIO, services, Docker Desktop k8s, open-loop SLA"],
        ["20", "T6–T7 tables/plots from make profile", "Done — 96 + 38 rows, 3 required plots"],
        ["30", "Report + presentation analysis", "Results docx + this GitHub map; presentation outline in the results doc"],
    ])

    para_link(doc, "Open the repository: ", REPO, REPO)
    doc.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
