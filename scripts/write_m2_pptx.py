"""CSE 8001 Milestone 2 — 20-slide presentation."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "CSE8001_Milestone2_Presentation.pptx"
PLOTS = ROOT / "docs" / "plots"

NAVY = RGBColor(0x0B, 0x1F, 0x33)
NAVY2 = RGBColor(0x12, 0x2A, 0x44)
NAVY3 = RGBColor(0x1A, 0x3A, 0x58)
GOLD = RGBColor(0xC9, 0xA2, 0x27)
CREAM = RGBColor(0xF4, 0xF0, 0xE6)
MUTED = RGBColor(0x9B, 0xB0, 0xC2)
TEAL = RGBColor(0x3D, 0xB3, 0xA6)
RED = RGBColor(0xD0, 0x6B, 0x6B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def rgb_of(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def set_run(run, size=18, color=CREAM, bold=False, italic=False, font="Calibri"):
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font
    rPr = run._r.get_or_add_rPr()
    ea = rPr.get_or_add_latin() if False else rPr
    for child in rPr.iter():
        if child.tag.endswith("}latin") or child.tag.endswith("}ea") or child.tag.endswith("}cs"):
            child.set("typeface", font)
    rFonts = rPr.find(qn("a:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("a:rFonts"), {})
        rPr.insert(0, rFonts)
    rFonts.set("ascii", font)
    rFonts.set("hAnsi", font)
    rFonts.set("cs", font)
    rFonts.set("eastAsia", font)


def box(slide, l, t, w, h, fill=None, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
    if fill is None:
        sh.fill.background()
    else:
        rgb_of(sh, fill)
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1.25)
    return sh


def round_box(slide, l, t, w, h, fill=NAVY2):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h)
    )
    rgb_of(sh, fill)
    try:
        sh.adjustments[0] = 0.08
    except Exception:
        pass
    return sh


def tb(slide, l, t, w, h, text, size=18, color=CREAM, bold=False, italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tx = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tx.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    try:
        tf._txBody.bodyPr.set("anchor", {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr", MSO_ANCHOR.BOTTOM: "b"}[anchor])
    except Exception:
        pass
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    set_run(run, size=size, color=color, bold=bold, italic=italic)
    return tf


def add_lines(tf, lines, size=16, color=CREAM, bold=False, space=8):
    first = True
    for line in lines:
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        p.space_after = Pt(space)
        p.alignment = PP_ALIGN.LEFT
        run = p.add_run()
        run.text = line
        set_run(run, size=size, color=color, bold=bold)


def footer(slide, n, total=20):
    box(slide, 0, 7.28, 13.333, 0.03, GOLD)
    tb(slide, 0.45, 7.32, 9.5, 0.18, "CSE 8001  ·  Milestone 2  ·  MOT17 as a calibrated serving system", 11, MUTED)
    tb(slide, 11.6, 7.32, 1.3, 0.18, f"{n}  /  {total}", 11, GOLD, align=PP_ALIGN.RIGHT)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def new_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box(slide, 0, 0, 13.333, 7.5, NAVY)
    box(slide, 0, 0, 0.12, 7.5, GOLD)
    return slide


def kicker(slide, text):
    tb(slide, 0.5, 0.22, 12.2, 0.28, text.upper(), 12, GOLD, bold=True)


def title(slide, text, y=0.42, size=28):
    tb(slide, 0.5, y, 12.3, 0.7, text, size, CREAM, bold=True)


def stat_card(slide, l, t, w, h, value, label, sub="", value_size=28):
    round_box(slide, l, t, w, h, NAVY2)
    tb(slide, l + 0.16, t + 0.14, w - 0.3, 0.5, value, value_size, GOLD, bold=True)
    tb(slide, l + 0.16, t + 0.62, w - 0.3, 0.45, label, 13, CREAM, bold=True)
    if sub:
        tb(slide, l + 0x16 / 100 + 0.16, t + 1.05, w - 0.3, 0.55, sub, 12, MUTED)


def style_table(table, col_widths, header=True):
    for i, w in enumerate(col_widths):
        table.columns[i].width = w
    for r_i, row in enumerate(table.rows):
        for cell in row.cells:
            cell.fill.solid()
            cell.fill.fore_color.rgb = GOLD if (header and r_i == 0) else (NAVY3 if r_i % 2 else NAVY2)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT
                for run in p.runs:
                    set_run(
                        run,
                        size=12 if r_i else 11,
                        color=NAVY if (header and r_i == 0) else CREAM,
                        bold=(r_i == 0) or False,
                    )
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text_frame.word_wrap = True


def put_table(slide, l, t, w, h, headers, rows, widths=None):
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(l), Inches(t), Inches(w), Inches(h))
    table = shape.table
    for i, hname in enumerate(headers):
        table.cell(0, i).text = hname
    for r, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            table.cell(r, c).text = str(val)
    emu_w = int(Inches(w))
    if widths is None:
        col_w = [emu_w // n_cols] * n_cols
    else:
        s = sum(widths)
        col_w = [int(emu_w * x / s) for x in widths]
    style_table(table, col_w)
    return table


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1
    s = new_slide(prs)
    tb(s, 0.55, 1.55, 12, 0.3, "CSE 8001  ·  MILESTONE 2  ·  GUIDE V4", 14, GOLD, bold=True)
    tb(s, 0.55, 1.95, 12.2, 1.6, "A MOT pipeline is not a detector.\nIt is a calibrated serving system.", 36, CREAM, bold=True)
    tb(
        s,
        0.55,
        4.0,
        12,
        1.3,
        "Correctness is HOTA on a frozen labeled slice. Latency is p95 under open-loop load.\n"
        "Cost is replica-cores. The SLA is a pair (p95, rate) — not FPS, not model size, not INT8.",
        18,
        MUTED,
    )
    tb(s, 0.55, 6.35, 12, 0.4, "Object detection + tracking on MOT17  ·  CPU-only  ·  no training", 15, CREAM)
    footer(s, 1)
    notes(
        s,
        "Open by refusing the naive frame: this is not a YOLO bake-off. Three quantities are defined "
        "on three different objects: HOTA on labeled frames, p95 on an open-loop arrival process, "
        "cost on replica-cores. Mixing them is how teams fail the oral.",
    )

    # 2
    s = new_slide(prs)
    kicker(s, "The result that constrains every later slide")
    title(s, "Almost all live error is detection, not association.")
    cards = [
        ("97.3", "Gold-input HOTA", "GT boxes → ByteTrack.\nTracker ceiling."),
        ("50.1", "Public FRCNN + BT", "Guide baseline.\nNot a served model."),
        ("47.0", "Best live YOLO", "imgsz=1280 + OC-SORT.\nWhat we can deploy."),
        ("20.6", "Live FRCNN-320", "MobileNet, 320 px.\nCPU-runnable two-stage."),
    ]
    for i, (v, lab, sub) in enumerate(cards):
        x = 0.45 + i * 3.2
        round_box(s, x, 1.45, 3.0, 2.55, NAVY2)
        tb(s, x + 0.18, 1.6, 2.65, 0.7, v, 36, GOLD, bold=True)
        tb(s, x + 0.18, 2.3, 2.65, 0.4, lab, 15, CREAM, bold=True)
        tb(s, x + 0.18, 2.75, 2.65, 0.95, sub, 13, MUTED)
    tb(
        s,
        0.5,
        4.25,
        12.3,
        1.6,
        "If gold HOTA is 97 and the live pipeline is 47, swapping ByteTrack for OC-SORT cannot close a "
        "50-point gap. Raising YOLO’s canvas from 640 to 1280 can. That single ablation decides the "
        "variant catalog, the bottleneck diagnosis, and the deploy recommendation.",
        17,
        CREAM,
    )
    tb(s, 0.5, 6.15, 12.3, 0.7, "HOTA is TrackEval combined on MOT17-02/04/09-FRCNN second halves (1,088 frames).", 14, MUTED)
    footer(s, 2)
    notes(s, "Say the gold ablation out loud. TA question: how do you know the tracker isn't the problem? Answer: 97.3.")

    # 3
    s = new_slide(prs)
    kicker(s, "Systems cut")
    title(s, "Three stages, three kinds of state.")
    stages = [
        ("DETECT", "Stateless", "One image → boxes.\nReplicas do not talk.\nDeployment."),
        ("TRACK", "Stateful", "Boxes over time → IDs.\nKalman + lost-track buffer.\nStatefulSet, sticky stream."),
        ("EVALUATE", "Offline", "IDs + GT → HOTA.\nAssertions need no labels.\nNot a user-facing replica."),
    ]
    for i, (name, kind, body) in enumerate(stages):
        x = 0.5 + i * 4.2
        round_box(s, x, 1.4, 3.95, 3.35, NAVY2)
        tb(s, x + 0.22, 1.55, 3.5, 0.4, name, 16, GOLD, bold=True)
        tb(s, x + 0.22, 2.0, 3.5, 0.4, kind, 22, CREAM, bold=True)
        tb(s, x + 0.22, 2.55, 3.5, 1.9, body, 16, MUTED)
    tb(
        s,
        0.5,
        5.0,
        12.3,
        1.7,
        "The unit of work is one frame of one stream — not a video, not a batch job. MOT17 is recorded "
        "at 30 FPS; that is the camera, not a CPU promise. Fuse the stages into one binary and you cannot "
        "scale the slow one, cache detections while profiling the tracker, or attribute error.",
        16,
        CREAM,
    )
    footer(s, 3)
    notes(s, "If asked why track is a StatefulSet: identity lives in RAM. Hash stream_id. Scale between videos.")

    # 4
    s = new_slide(prs)
    kicker(s, "T1  ·  Evaluation harness")
    title(s, "Accuracy is comparable only on a frozen slice.")
    round_box(s, 0.45, 1.4, 6.2, 5.3, NAVY2)
    tf = tb(s, 0.7, 1.55, 5.7, 5.0, "", 16)
    add_lines(
        tf,
        [
            "MOT17 public test has no ground truth.",
            "Guide v4: MOT17-02 / 04 / 09, FRCNN folders, static cameras.",
            "Split at half length. First half = development (tune only).",
            "Second half = test (every reported number). IDs from 1.",
            "1,087 dev frames · 1,088 test frames.",
            "File hashes in eval_slices/manifest.json.",
            "Primary metric: TrackEval HOTA, pedestrian pre-processing.",
            "Also: MOTA, IDF1, IDSW, detector P/R at IoU 0.5.",
        ],
        size=15,
        color=CREAM,
        space=10,
    )
    round_box(s, 6.9, 1.4, 5.95, 5.3, NAVY2)
    tb(s, 7.15, 1.6, 5.5, 0.4, "Why this is theory, not bureaucracy", 16, GOLD, bold=True)
    tf = tb(s, 7.15, 2.15, 5.5, 4.3, "", 15)
    add_lines(
        tf,
        [
            "DPM / FRCNN / SDP copies share pixels. Using all three triples work without a new scene.",
            "A 7-sequence unweighted mean (Milestone 1) is a different estimand than TrackEval combine_sequences on 02/04/09.",
            "We report both. Later milestones compare on the guide slice only.",
            "Thresholds, top-k, tracker YAML: development only. Test is locked.",
        ],
        size=15,
        color=CREAM,
        space=12,
    )
    footer(s, 4)
    notes(s, "M1 used 5,316 frames across 7 videos. Guide uses 1,088. Don't mix those HOTA numbers in one sentence.")

    # 5
    s = new_slide(prs)
    kicker(s, "Metrics that do not substitute for each other")
    title(s, "HOTA is the objective. Assertions are a health signal.")
    put_table(
        s,
        0.45,
        1.35,
        12.4,
        2.6,
        ["Quantity", "What it scores", "Failure mode if you use it as HOTA"],
        [
            ["HOTA", "DetA × AssA, with LocA", "— this is the guide primary metric"],
            ["MOTA", "FP / FN / IDSW (detection-heavy)", "Healthy MOTA, churning IDs"],
            ["IDF1", "Identity F1", "Ignores localization quality"],
            ["A1∧A2∧A3", "Label-free kinematics / shape / count", "Passes on 3 large people in the foreground"],
        ],
        widths=[1.6, 4.2, 5.0],
    )
    round_box(s, 0.45, 4.2, 6.2, 2.45, NAVY2)
    tb(s, 0.7, 4.35, 5.8, 2.1, "On 12 Milestone 1 configs, Spearman ρ(HOTA, A1∧A2∧A3) ≈ −0.89. "
       "A2 (aspect ∈ [1, 6]) fails more when recall is high: better detectors emit truncated squat boxes at the border. "
       "A 100% assertion pass with 25% recall means the tracks that exist look like people — not that tracking is good.", 15, CREAM)
    round_box(s, 6.9, 4.2, 5.95, 2.45, NAVY2)
    tb(s, 7.15, 4.35, 5.5, 2.1, "Detector P/R at IoU 0.5 is computed before the tracker. That split answers: "
       "“YOLO never saw the person” versus “ByteTrack threw the box away.” "
       "In this pipeline the first sentence is almost always the true one.", 15, CREAM)
    footer(s, 5)
    notes(s, "If a TA says 'your assertions pass so accuracy is high' — that is the trap. Quote −0.89.")

    # 6
    s = new_slide(prs)
    kicker(s, "T1  ·  Two reference points the guide requires")
    title(s, "A detector–tracker pair without baselines is a slogan.")
    round_box(s, 0.45, 1.4, 6.2, 5.3, NAVY2)
    tb(s, 0.7, 1.55, 5.7, 0.4, "Required baseline", 16, GOLD, bold=True)
    tb(s, 0.7, 2.05, 5.7, 4.3,
       "ByteTrack defaults on MOT17’s public FRCNN detections.\n\n"
       "HOTA 50.1  ·  det precision 90%  ·  det recall 46%.\n\n"
       "This is not our live Faster R-CNN. It is an offline box file from a heavy two-stage detector. "
       "It answers: is YOLO actually better than what the benchmark already ships?\n\n"
       "Answer: no. Our best live YOLO is 47.0. Close, messier, deployable.",
       16, CREAM)
    round_box(s, 6.9, 1.4, 5.95, 5.3, NAVY2)
    tb(s, 7.15, 1.55, 5.5, 0.4, "Gold-input ablation", 16, GOLD, bold=True)
    tb(s, 7.15, 2.05, 5.5, 4.3,
       "Feed ground-truth pedestrian boxes (class 1, consider-flag 1) to the tracker. Skip detection.\n\n"
       "HOTA 97.3. ID switches ≈ 0.\n\n"
       "Interpretation: association is not the scientific problem on this slice. "
       "Every later design choice that spends complexity on the tracker instead of recall is misallocated.",
       16, CREAM)
    footer(s, 6)
    notes(s, "Public FRCNN ≠ our MobileNet FRCNN. Never say 'Faster R-CNN HOTA 50' and 'Faster R-CNN HOTA 21' without naming which.")

    # 7
    s = new_slide(prs)
    kicker(s, "Why YOLO-1280 wins among models we can serve")
    title(s, "MOT17 pedestrians die in the letterbox, not in the tracker.")
    tb(
        s,
        0.5,
        1.25,
        12.3,
        1.15,
        "Cameras are often 1920×1080. A far-field person is 20–40 px tall. Detectors do not see that image. "
        "They resize to a square canvas (imgsz). At 640, that person is a handful of pixels. A COCO-pretrained nano model does not fire. "
        "No box ⇒ the tracker cannot invent an ID.",
        16,
        CREAM,
    )
    put_table(
        s,
        0.45,
        2.55,
        12.4,
        2.55,
        ["Pedestrian height (original frame)", "YOLO-640 recall", "YOLO-1280 recall", "FRCNN MV3-320 recall"],
        [
            ["< 40 px", "12.9%", "47.4%", "2.1%"],
            ["40–80 px", "39.9%", "61.3%", "7.4%"],
            ["80–160 px", "49.0%", "59.4%", "20.4%"],
            ["≥ 160 px", "74.4%", "80.9%", "52.4%"],
        ],
        widths=[3.2, 2.2, 2.4, 2.6],
    )
    tb(
        s,
        0.5,
        5.3,
        12.3,
        1.5,
        "Raising imgsz 640 → 1280 almost quadruples small-person recall. Guide-slice HOTA follows: 36.6 → 46.7. "
        "ByteTrack-low moves TrackEval recall ~1 point. The tracker cannot recover deletions. "
        "This is why “YOLO performs well” versus our live two-stage: not because one-stage is universally more accurate, "
        "but because we can afford a 1280 canvas on CPU and we could not afford a full ResNet-50 Faster R-CNN (0.13 FPS).",
        15,
        CREAM,
    )
    footer(s, 7)
    notes(s, "ResNet-50 FRCNN ~0.13 FPS; 5316 frames ≈ 11 hours. MobileNet 320 is 16 FPS and scientifically handicapped.")

    # 8
    s = new_slide(prs)
    kicker(s, "The honest comparison")
    title(s, "YOLO finds more people. Public FRCNN is cleaner. HOTA is both.")
    put_table(
        s,
        0.45,
        1.35,
        12.4,
        3.35,
        ["System", "HOTA", "Det recall", "Det precision", "Served?"],
        [
            ["Gold GT → ByteTrack", "97.3", "100%", "100%", "Ablation"],
            ["Public MOT17 FRCNN → ByteTrack", "50.1", "45.7%", "90.2%", "No — box file"],
            ["YOLO26n-1280 → OC-SORT", "47.0", "64.5%", "28.7%", "Yes"],
            ["YOLO26n-640 → ByteTrack", "36.6", "54.7%", "40.4%", "Yes (SLA default)"],
            ["Faster R-CNN MobileNet-320", "20.6", "29.9%", "27.3%", "Yes — and it loses"],
        ],
        widths=[3.4, 1.3, 1.6, 1.8, 2.2],
    )
    tb(
        s,
        0.5,
        4.9,
        12.3,
        1.8,
        "YOLO-1280 recall exceeds the public FRCNN file (64% vs 46%) and still loses HOTA because precision is 29% vs 90%. "
        "Junk boxes tax DetA and confuse association. Our MobileNet Faster R-CNN loses on both axes: it misses the crowd "
        "and is not precise. MOTA is near zero. Calling it “Faster R-CNN” without “MobileNet 320, CPU” is misleading.",
        16,
        CREAM,
    )
    footer(s, 8)
    notes(s, "If asked 'is YOLO SOTA on MOT17?' — No. It is the best deployable detector in this CPU stack.")

    # 9
    s = new_slide(prs)
    kicker(s, "T2  ·  Variant catalog")
    title(s, "“YOLO” is not an operating point. A registry is.")
    tb(s, 0.5, 1.25, 12.3, 0.7, "≥4 variants per scalable stage in MinIO (name, version, source, size, offline HOTA). "
       "The image loads MODEL_NAME. No rebuild.", 16, MUTED)
    put_table(
        s,
        0.45,
        2.05,
        12.4,
        3.55,
        ["Stage", "Variant", "Scientific knob", "What it tests"],
        [
            ["Detect", "yolo26n-pt-imgsz640", "Default family / size", "Reference for the SLA"],
            ["Detect", "yolo26n-pt-imgsz1280", "Input resolution", "Small-person recall"],
            ["Detect", "yolo26n-pt-imgsz640-skip2", "Frame skip", "Deliberate recall sacrifice"],
            ["Detect", "onnx / onnx-int8 @ 640", "Graph opt + dynamic INT8", "Latency at ~constant HOTA"],
            ["Track", "ByteTrack / low / long", "Thresholds, buffer=90", "Occlusion vs junk boxes"],
            ["Track", "OC-SORT", "Tracker family", "Does association family matter?"],
        ],
        widths=[1.4, 3.2, 2.8, 3.4],
    )
    tb(s, 0.5, 5.8, 12.3, 1.0, "ONNX / INT8 stay within ~1 HOTA of PyTorch-640. They are not how you “meet the SLA.” "
       "TensorRT is undefined on CPU-only VMs. Quantization is a variant, not a contract.", 16, CREAM)
    footer(s, 9)
    notes(s, "INT8 here is ORT dynamic MatMul/Gemm, not a full ConvInteger graph. Say that if asked about quantization quality.")

    # 10
    s = new_slide(prs)
    kicker(s, "T3  ·  Serving contract")
    title(s, "gRPC + a queue, with sticky identity for video.")
    items = [
        ("Registry-selected weights", "MODEL_NAME / MODEL_VERSION pull artifacts from MinIO. The container tag mot17-serve:local does not change."),
        ("Configurable batching", "Requests wait until BATCH_SIZE or BATCH_TIMEOUT. On CPU YOLO, a “batch” is often sequential inference plus timeout wait — measure it, don’t assume GPU lore."),
        ("Prometheus /metrics", "request count, latency histogram, queue length, current batch size, assertion pass/fail. These are how p50/p95/p99 exist after the fact."),
        ("Sticky tracker routing", "md5(stream_id) % TRACKER_REPLICAS → track-{shard}.track.mot17.svc.cluster.local. Live run: MOT17-02-DPM → track-0. Re-sort each Track RPC by (stream_id, frame_id)."),
    ]
    for i, (h, b) in enumerate(items):
        y = 1.3 + i * 1.25
        round_box(s, 0.45, y, 12.4, 1.15, NAVY2)
        tb(s, 0.7, y + 0.12, 12.0, 0.32, h, 16, GOLD, bold=True)
        tb(s, 0.7, y + 0.46, 12.0, 0.55, b, 14, CREAM)
    footer(s, 10)
    notes(s, "Scale tracker between videos. Mid-stream scale resets Kalman state → HOTA collapse unrelated to the model.")

    # 11
    s = new_slide(prs)
    kicker(s, "Anatomy of a millisecond")
    title(s, "p95 is not one cause. Split the clock.")
    parts = [
        ("Queueing", "Waiting in the batcher or behind an in-flight batch. Grows as λ → μ. This is the term a closed-loop client refuses to measure."),
        ("Inference", "YOLO forward or Kalman update. For YOLO: imgsz, runtime, threads. For ByteTrack: number of boxes the detector just emitted."),
        ("SerDes / decode", "JPEG → array, protobuf copy. A few ms on this CPU path. Can dominate on a fast GPU if you are careless."),
    ]
    for i, (h, b) in enumerate(parts):
        x = 0.45 + i * 4.2
        round_box(s, x, 1.4, 4.0, 3.2, NAVY2)
        tb(s, x + 0.2, 1.55, 3.6, 0.45, h, 20, GOLD, bold=True)
        tb(s, x + 0.2, 2.15, 3.6, 2.2, b, 15, CREAM)
    tb(
        s,
        0.5,
        4.85,
        12.3,
        1.85,
        "A stage is the bottleneck if its queue + infer dominate the sum, and if adding replicas there raises the max rate "
        "at which p95 still meets the SLO. Here that stage is detect. The tracker is a few milliseconds and saturates far "
        "above YOLO. Scaling track replicas does not fix a missed SLA. Two cores on one replica is not 2× one core: "
        "YOLO26n on CPU is only weakly parallel inside predict().",
        16,
        CREAM,
    )
    footer(s, 11)
    notes(s, "At T0, queue p95 rose to ~88 ms while infer stayed ~27 ms. That queueing is the closed-loop lie made visible.")

    # 12
    s = new_slide(prs)
    kicker(s, "T5  ·  Load")
    title(s, "Cameras do not wait. The generator must not wait either.")
    round_box(s, 0.45, 1.4, 6.2, 5.3, NAVY2)
    tb(s, 0.7, 1.55, 5.7, 0.4, "Closed-loop (the lie)", 18, RED, bold=True)
    tb(s, 0.7, 2.1, 5.7, 4.3,
       "Send frame i+1 only after frame i returns.\n\n"
       "In-system requests ≤ client threads (often 1).\n\n"
       "Queueing delay cannot grow. Measured latency collapses toward service time. "
       "Throughput looks like 1 / mean service. The system looks faster and more scalable than it is.",
       16, CREAM)
    round_box(s, 6.9, 1.4, 5.95, 5.3, NAVY2)
    tb(s, 7.15, 1.55, 5.5, 0.4, "Open-loop (the experiment)", 18, TEAL, bold=True)
    tb(s, 7.15, 2.1, 5.5, 4.3,
       "Schedule request i at t0 + i / λ, whether or not earlier calls returned.\n\n"
       "If λ > μ, a queue builds and p95 explodes. That explosion is the scale signal.\n\n"
       "Little’s law: L = λW. Requests come from the labeled test-slice pool so accuracy under load is the same GT as offline.",
       16, CREAM)
    footer(s, 12)
    notes(s, "Pool: eval_slices/MOT17_test. Exhausted pool cycles with a new stream_id so tracker state resets.")

    # 13
    s = new_slide(prs)
    kicker(s, "T5  ·  SLA  —  a pair, not a storage budget")
    title(s, "Latency objective × target rate. Calibrated so one replica cannot win.")
    steps = [
        ("L0", "63.7 ms", "p95 at low load, 1×1 YOLO-640 + ByteTrack. Queue ≈ 0. This is service time."),
        ("SLO", "127.4 ms", "2 × L0. Headroom for some queueing, not collapse. Inherited by every other variant."),
        ("T0", "38.4 fps", "Highest open-loop rate with p95 still ≤ SLO on that one replica."),
        ("Target", "153.6 fps", "4 × T0. Requires scaling. Not 30 FPS. Not INT8. Not model size."),
    ]
    for i, (k, v, b) in enumerate(steps):
        x = 0.4 + i * 3.2
        round_box(s, x, 1.4, 3.05, 3.55, NAVY2)
        tb(s, x + 0.15, 1.55, 2.75, 0.35, k, 14, GOLD, bold=True)
        tb(s, x + 0.15, 1.95, 2.75, 0.7, v, 26, CREAM, bold=True)
        tb(s, x + 0.15, 2.75, 2.75, 2.0, b, 14, MUTED)
    tb(
        s,
        0.5,
        5.2,
        12.3,
        1.6,
        "A latency bound with no rate is trivial (one frame a minute). A rate with no latency bound is trivial (queue forever). "
        "Together: at this offered load, the 95th-percentile frame still finishes in time. "
        "p95, not the mean: a detector that is 20 ms usually and 2 s occasionally has a fine mean and a broken tracker.",
        16,
        CREAM,
    )
    footer(s, 13)
    notes(s, "Do not say 'we defined model storage to a metric and reached it by quantization.' That is a different paper.")

    # 14
    s = new_slide(prs)
    kicker(s, "T6  ·  Per-stage profiling")
    title(s, "96 measured points. Accuracy is invariant to replica count.")
    facts = [
        ("4 × 4 × {1,4,8}", "variants × resource configs × batch. Cost = replicas × cores."),
        ("~34 fps / replica", "YOLO-640, batch 1, max open-loop rate still inside the SLO."),
        ("~8 fps / replica", "YOLO-1280. Four times the pixels, roughly a quarter the capacity."),
        ("Tracker: few ms", "Saturates far above detect. Cache detections when profiling it."),
    ]
    for i, (v, b) in enumerate(facts):
        y = 1.35 + (i % 2) * 2.35
        x = 0.45 + (i // 2) * 6.4
        round_box(s, x, y, 6.15, 2.2, NAVY2)
        tb(s, x + 0.25, y + 0.25, 5.7, 0.7, v, 24, GOLD, bold=True)
        tb(s, x + 0.25, y + 1.05, 5.7, 0.85, b, 16, CREAM)
    footer(s, 14)
    notes(s, "If HOTA moves with replica count, the measurement is wrong: different frames, reset state, or GT leak. ceil(153.6/34.3) = 5 detect replicas.")

    # 15 plot
    s = new_slide(prs)
    kicker(s, "T6  ·  Required plot")
    title(s, "Accuracy vs p95: horizontal bands mean HOTA is not a replica effect.")
    img = PLOTS / "t6_accuracy_vs_p95.png"
    if img.is_file():
        s.shapes.add_picture(str(img), Inches(0.45), Inches(1.3), height=Inches(5.7))
    tb(s, 8.3, 1.5, 4.6, 5.2,
       "Read this plot as a negative result that is scientifically positive.\n\n"
       "Points of the same variant stack at one HOTA and fan out in p95 as you add replicas or change batch.\n\n"
       "If they fanned in HOTA, stop the presentation: the harness is broken.\n\n"
       "The interesting movement is vertical across variants: imgsz 640 → 1280.",
       15, CREAM)
    footer(s, 15)
    notes(s, "Walk a finger along one color: p95 changes, HOTA does not.")

    # 16 plot
    s = new_slide(prs)
    kicker(s, "T6  ·  Required plot")
    title(s, "Accuracy vs max SLO throughput: the capacity price of 1280.")
    img = PLOTS / "t6_accuracy_vs_throughput.png"
    if img.is_file():
        s.shapes.add_picture(str(img), Inches(0.45), Inches(1.3), height=Inches(5.7))
    tb(s, 8.3, 1.5, 4.6, 5.2,
       "Max throughput meeting SLO = highest open-loop λ with p95 ≤ 127 ms.\n\n"
       "YOLO-640 sits to the right (capacity).\n"
       "YOLO-1280 sits up (HOTA) and left (slow).\n\n"
       "That is the Pareto the SLA will force you to pick from. "
       "You cannot silently retune the SLO to “whatever 1280 can do.”",
       15, CREAM)
    footer(s, 16)
    notes(s, "The SLO is inherited from the 640 reference. That is not unfair; it is the point of one contract.")

    # 17
    s = new_slide(prs)
    kicker(s, "T7  ·  End-to-end")
    title(s, "At 4×T0, zero of the 1–4 replica live points meet the SLA.")
    img = PLOTS / "t7_cost_accuracy_pareto.png"
    if img.is_file():
        s.shapes.add_picture(str(img), Inches(0.35), Inches(1.25), height=Inches(5.75))
    tb(s, 8.15, 1.4, 4.75, 5.4,
       "Gold (≈97 HOTA) is an ablation, not a detector you can serve. Do not put it on the deploy front.\n\n"
       "Live detect+track at 153.6 fps: p95 goes to seconds. Queueing, not a bad tracker.\n\n"
       "That is evidence the target is doing its job.\n\n"
       "T6 already told us: 153.6 / 34 ≈ 5 YOLO-640 detect replicas.",
       15, CREAM)
    footer(s, 17)
    notes(s, "38 T7 rows: cached cross-product HOTA, live cost-2 and cost-3 topologies, gold-input.")

    # 18
    s = new_slide(prs)
    kicker(s, "T7  ·  The oral questions")
    title(s, "“Optimal” is a function of λ. Upstream barely changes downstream.")
    round_box(s, 0.45, 1.4, 6.2, 5.3, NAVY2)
    tb(s, 0.7, 1.55, 5.7, 0.4, "Does more than one config meet the SLA?", 16, GOLD, bold=True)
    tb(s, 0.7, 2.1, 5.7, 4.3,
       "At 153.6 fps, not among 1–4 replica live points.\n\n"
       "At T0 (≈38 fps), several cheap 640-class points do, and YOLO-1280 becomes feasible with replicas.\n\n"
       "So “best” is not a row in a table. It is an argmax over a load. "
       "If λ is the SLA target, pick capacity. If λ is low and HOTA is the objective, pick 1280.",
       16, CREAM)
    round_box(s, 6.9, 1.4, 5.95, 5.3, NAVY2)
    tb(s, 7.15, 1.55, 5.5, 0.4, "Does the detector change the best tracker?", 16, GOLD, bold=True)
    tb(s, 7.15, 2.1, 5.5, 4.3,
       "Weakly. 640 prefers ByteTrack; 1280 prefers OC-SORT, by ~1 HOTA.\n\n"
       "imgsz 640 → 1280 is ~+10 HOTA. Tracker family is a footnote.\n\n"
       "That is the opposite of a pipeline where ASR model family flips the best punctuator. "
       "Here the stages are not informationally entangled. Detection dominates.",
       16, CREAM)
    footer(s, 18)
    notes(s, "Guide asks this coupling question so you don't assume independence. We measured a small coupling.")

    # 19
    s = new_slide(prs)
    kicker(s, "Deploy recommendation")
    title(s, "At the SLA target: buy detect replicas, not a bigger canvas.")
    round_box(s, 0.45, 1.35, 12.4, 2.35, NAVY2)
    tb(s, 0.7, 1.5, 12.0, 0.4, "Contract: p95 ≤ 127 ms  at  153.6 frames/s", 18, GOLD, bold=True)
    tb(s, 0.7, 2.05, 12.0, 1.4,
       "Detect  yolo26n-pt-imgsz640   ·   5 replicas × 1 CPU core   ·   batch 1\n"
       "Track   ByteTrack             ·   1 replica × 1 core\n"
       "Cost 6 replica-cores   ·   Guide-slice HOTA 36.6   ·   ./scripts/scale_stage.sh detect 5",
       18, CREAM)
    left = [
        ("If λ drops to T0 ≈ 38 fps", "YOLO-1280 + OC-SORT, 1 detect replica, cost 2, HOTA 47.0. Accuracy-optimal among served models."),
        ("What we refuse", "Scaling the tracker mid-stream. Rebuilding the image to change MODEL_NAME. Calling INT8 “the SLA.” Training."),
    ]
    for i, (h, b) in enumerate(left):
        x = 0.45 + i * 6.4
        round_box(s, x, 3.9, 6.15, 2.55, NAVY2)
        tb(s, x + 0.25, 4.05, 5.7, 0.45, h, 16, GOLD, bold=True)
        tb(s, x + 0.25, 4.55, 5.7, 1.65, b, 15, CREAM)
    footer(s, 19)
    notes(s, "YOLO-1280 would need ~20 replicas for the same rate. Not a latency-feasible accuracy upgrade at this SLA.")

    # 20
    s = new_slide(prs)
    kicker(s, "What to remember  ·  what Milestone 3 consumes")
    title(s, "Four claims, all measured.")
    claims = [
        ("01", "Error is detection.", "Gold 97 vs live 47. Tracker family is ~1 HOTA."),
        ("02", "Small people are an imgsz problem.", "640→1280 is the accuracy lever; 320-px FRCNN is a handicapped two-stage."),
        ("03", "The SLA is (p95, λ).", "127 ms @ 153.6 fps. Open-loop. One replica cannot meet it. Quantization is not the contract."),
        ("04", "Optimum depends on λ.", "Target rate → YOLO-640 × 5. Low load → YOLO-1280. Accuracy ≠ replica count."),
    ]
    for i, (n, h, b) in enumerate(claims):
        y = 1.3 + i * 1.22
        round_box(s, 0.45, y, 12.4, 1.12, NAVY2)
        tb(s, 0.65, y + 0.28, 0.7, 0.5, n, 20, GOLD, bold=True)
        tb(s, 1.45, y + 0.14, 11.1, 0.38, h, 18, CREAM, bold=True)
        tb(s, 1.45, y + 0.55, 11.1, 0.45, b, 14, MUTED)
    footer(s, 20)
    notes(
        s,
        "Close: Milestone 3’s optimizer should take T6/T7 tables as the feasible set — HOTA, p95, max SLO throughput, cost — "
        "and must not treat assertion pass rate as the objective. Repo: github.com/Sreebhargavibalijaa/CSE8001---Object-Detection",
    )

    prs.save(OUT)
    print(f"wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
