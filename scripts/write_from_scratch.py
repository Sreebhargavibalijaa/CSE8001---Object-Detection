"""5–6 page from-scratch explanation of the MOT17 pipeline and why YOLO wins/loses."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "CSE8001_Milestone2_From_Scratch_Theory.docx"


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
            table.rows[r].cells[c].text = str(value)
            for paragraph in table.rows[r].cells[c].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9)
    doc.add_paragraph("")


def heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def para(doc, text):
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.font.size = Pt(11)
    paragraph.paragraph_format.space_after = Pt(10)
    paragraph.paragraph_format.line_spacing = 1.35
    paragraph.paragraph_format.first_line_indent = Inches(0.2)
    return paragraph


def build():
    doc = Document()
    section = doc.sections[0]
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("What this pipeline is, from scratch")
    run.bold = True
    run.font.size = Pt(20)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("CSE 8001 Milestone 2  ·  MOT17 detection and tracking  ·  why YOLO "
                    "beats our other detectors, and why that is not the whole story")
    r.font.size = Pt(12)

    heading(doc, "1. The problem, in plain language")
    para(
        doc,
        "Imagine a security camera looking at a street. Every thirtieth of a second it produces "
        "one photograph. In that photograph there are people: some close and tall, some far away "
        "and only a few dozen pixels high, some walking behind a car for a moment and coming out "
        "the other side. The scientific job is not only to draw a box around each person in one "
        "frame. It is to give that person a stable identity across time — person 7 is still person "
        "7 twenty frames later — and then to say, with a number, how well we did. That problem is "
        "called multi-object tracking (MOT). The dataset we use is MOT17, a standard set of "
        "pedestrian videos with human-drawn ground-truth boxes and IDs. Our pipeline is the "
        "machine that takes those frames and produces those identities.",
    )
    para(
        doc,
        "Milestone 1 built that machine inside a notebook: run a detector, run a tracker, score "
        "it. Milestone 2 asks a different question. Once the machine is a live service, which "
        "choices of model, batch size, and number of copies (replicas) give you accuracy, speed, "
        "and cost you can actually deploy? To answer that, you first have to understand what each "
        "stage is doing and which errors are even possible. That is what this note is for. It "
        "starts from zero. No table in the results document makes sense until this story is clear.",
    )

    heading(doc, "2. A video is not one request. A frame is.")
    para(
        doc,
        "MOT17 is recorded at 30 frames per second. That 30 is a property of the camera, not a "
        "promise our computer can keep. On a CPU, a YOLO model may need tens of milliseconds to "
        "look at one image. If it needs 50 ms, it can finish at most 20 images per second, not 30. "
        "So we do not treat “one video” as one job. We treat one frame of one video stream as one "
        "request. Latency is milliseconds per frame. Throughput is frames per second. If we hid "
        "the whole video inside a single call, we would never see the queue that builds when "
        "frames arrive faster than the model can finish them, and we would never see the tracker "
        "forget an identity because a late box arrived after the person had already moved.",
    )
    para(
        doc,
        "MOT17 ships each of seven training videos three times, with folder names ending in "
        "-DPM, -FRCNN, and -SDP. The pixels are identical. Only the public detection files "
        "differ. Using all three copies would triple the work without adding a new street scene. "
        "We therefore use one copy of each video for Milestone 1. The course guide further "
        "restricts the numbers we are allowed to compare: only the three static-camera sequences "
        "MOT17-02, 04, and 09, FRCNN folders, split at half length. The first half is development "
        "(we may look at it while choosing thresholds). The second half is test (every number we "
        "report). Public MOT17 test has no labels, so all HOTA in this project is on those labeled "
        "train halves, with frame IDs renumbered from 1.",
    )

    heading(doc, "3. Three stages, not one model")
    para(
        doc,
        "The pipeline has three cuts, and they are not the same kind of computation. Stage one is "
        "detection. A detector looks at a single image and answers: where are the people, as "
        "axis-aligned boxes, each with a confidence score. It has no memory. Frame 10 does not "
        "know that frame 9 existed. That is why detection is easy to copy onto several machines "
        "at once: two frames never need to talk to each other.",
    )
    para(
        doc,
        "Stage two is tracking. A tracker takes the boxes from this frame and the boxes from the "
        "previous frames and answers: which box is the same person. ByteTrack and OC-SORT keep, "
        "in memory, a Kalman filter and a track ID for every active person. That state is why "
        "tracking is not like detection. If frame 10 of video A is sent to replica 1 and frame 11 "
        "of video A is sent to replica 2, replica 2 has an empty memory. It will invent new IDs. "
        "HOTA will collapse for a reason that has nothing to do with YOLO. So we pin one video "
        "stream to one tracker process, in frame order, by hashing the stream name. Scale the "
        "tracker between videos, never in the middle of a video.",
    )
    para(
        doc,
        "Stage three is evaluation. It is not served to users. It compares the tracker’s IDs to "
        "the human labels and produces HOTA, MOTA, IDF1, and a set of label-free sanity checks "
        "called assertions (does this box jump impossibly far? is it the shape of a person? did "
        "the count of people explode?). Evaluation needs ground truth. Detection and tracking do "
        "not. That split is why we can put detect and track on Kubernetes as live services and "
        "still score them later on the labeled test slice.",
    )

    heading(doc, "4. What a detector actually does, and the families we ran")
    para(
        doc,
        "A detector is a neural network trained on still images of objects (here, COCO people) "
        "that outputs boxes. There is more than one way to build that network, and the way you "
        "build it changes both accuracy and speed. We ran three families. Understanding the "
        "difference is the whole of “why YOLO performs well compared with the other detectors "
        "we actually served.”",
    )
    para(
        doc,
        "YOLO (we use Ultralytics YOLO26n, the nano size) is a one-stage detector. One-stage "
        "means: look at the image once, predict boxes and scores in a single forward pass. There "
        "is no separate “propose regions, then classify each region” loop. That is why YOLO is "
        "fast enough to profile thousands of MOT17 frames on a laptop CPU. Nano means it is the "
        "small member of the family: few million parameters, small file (~5 MB), lower capacity "
        "than YOLO-s/m/l. We did not train it. We used the public COCO weights. MOT17 people are "
        "not COCO studio photos; they are small, crowded, and often truncated at the frame edge. "
        "So a pretrained nano YOLO is a reasonable, not magical, pedestrian detector.",
    )
    para(
        doc,
        "Faster R-CNN is a two-stage detector. Stage A (the region proposal network) looks at "
        "the image and says “here are candidate rectangles.” Stage B classifies each candidate "
        "as person or not and refines the box. Two-stage detectors are classically more precise: "
        "they spend extra compute rejecting junk boxes. The original MOT17 public detections "
        "that the benchmark ships were produced by a strong Faster R-CNN. That file is not our "
        "live service; it is a text file of boxes. When we tried to run torchvision’s Faster "
        "R-CNN ResNet-50 FPN ourselves on CPU, it ran at about 0.13 frames per second. A "
        "5,300-frame sweep would have taken around eleven hours. That model is scientifically "
        "famous and operationally useless on the course CPU, so we replaced the live Faster "
        "R-CNN with MobileNetV3-Large 320-FPN: still two-stage, still Faster R-CNN, but a mobile "
        "backbone and a 320-pixel input. It runs at about 16 frames per second on this machine. "
        "That is the Faster R-CNN we actually compare against YOLO.",
    )
    para(
        doc,
        "DETR (ResNet-50, transformer decoder) is still in detect.py for completeness. We did "
        "not put it in the default sweep. It is slow on CPU and was not needed to answer the "
        "variant questions the milestone asks. TensorRT is not used: the machines are CPU-only. "
        "Graph optimization is ONNX Runtime; quantization is ONNX Runtime dynamic INT8 on "
        "MatMul/Gemm layers.",
    )

    heading(doc, "5. The fact that surprises people: YOLO is not “the best detector on MOT17”")
    para(
        doc,
        "If you only look at the models we serve, YOLO wins, and it wins by a lot. On the guide "
        "test slice (MOT17-02/04/09 FRCNN second halves, 1,088 frames, TrackEval combined HOTA) "
        "YOLO26n at input size 1280 plus OC-SORT is HOTA 47.0. The same YOLO at 640 plus ByteTrack "
        "is HOTA 36.6. Our live Faster R-CNN MobileNet 320 plus ByteTrack is HOTA 20.6. So among "
        "deployable detectors, YOLO is clearly better than the two-stage model we can actually "
        "run. That is the sentence you can say in the presentation. It is true, and the rest of "
        "this section explains why.",
    )
    para(
        doc,
        "It is not the only sentence. The MOT17 public FRCNN detection file — the boxes the "
        "dataset already contains, produced offline by a heavy Faster R-CNN — plus ByteTrack is "
        "HOTA 50.1 on the same slice. That is higher than our best YOLO. Gold input (feed the "
        "tracker the human boxes, skip detection entirely) is HOTA 97.3. So: a perfect detector "
        "would give us ~97. A strong offline Faster R-CNN gives ~50. Our best live YOLO gives "
        "~47. Our live MobileNet Faster R-CNN gives ~21. YOLO is the best thing we can serve. "
        "It is not better than the MOT17 public detector. Pretending otherwise would be wrong, "
        "and the baseline exists in the guide so teams cannot skip that comparison.",
    )
    add_table(
        doc,
        ["what we ran", "HOTA", "detector recall", "detector precision", "what it is"],
        [
            ["Gold GT boxes → ByteTrack", "97.3", "100%", "100%", "tracker ceiling, not a detector"],
            ["Public MOT17 FRCNN → ByteTrack", "50.1", "45.7%", "90.2%", "guide baseline; not served"],
            ["YOLO26n imgsz=1280 → OC-SORT", "47.0", "64.5%", "28.7%", "best live YOLO pipeline"],
            ["YOLO26n imgsz=1280 → ByteTrack", "46.7", "64.5%", "28.7%", "chosen M1 config on this slice"],
            ["YOLO26n imgsz=960 → ByteTrack", "43.7", "62.6%", "36.0%", "middle resolution"],
            ["YOLO26n imgsz=640 → ByteTrack", "36.6", "54.7%", "40.4%", "fast live default"],
            ["Faster R-CNN MV3-320 → ByteTrack", "20.6", "29.9%", "27.3%", "CPU two-stage we can run"],
        ],
    )
    para(
        doc,
        "Read the precision and recall columns together. YOLO-1280 actually finds more of the "
        "labeled people than the public FRCNN file does (64% recall vs 46%). It also dumps a "
        "huge number of extra boxes (precision 29% vs 90%). HOTA punishes both misses and junk. "
        "That is why a messier high-recall YOLO can lose to a cleaner lower-recall FRCNN file. "
        "Our MobileNet Faster R-CNN loses on both sides: it misses most people and the boxes it "
        "does emit are not clean. MOTA for that model is near zero or negative on some sequences. "
        "It is a two-stage detector in name, not a MOT17-quality Faster R-CNN.",
    )

    heading(doc, "6. Why YOLO beats our Faster R-CNN: small people and input size")
    para(
        doc,
        "MOT17 cameras are often 1920×1080. A pedestrian far down the sidewalk may be 20 to 40 "
        "pixels tall. A detector does not look at 1920×1080 natively. It letterboxes (resize and "
        "pad) the image to a square canvas whose side length we call imgsz. YOLO’s default canvas "
        "is 640×640. After that resize, a 30-pixel-tall person occupies only a handful of pixels. "
        "The nano model, trained on COCO objects that were usually larger, simply does not fire. "
        "Those people never become boxes. The tracker cannot invent an ID for a box it never "
        "received. HOTA, MOTA, and recall all fall together. This is not “YOLO is bad at tracking.” "
        "This is “the detector never saw the person.” We measured that directly: detection recall "
        "at IoU 0.5, before the tracker, binned by ground-truth height, on all seven videos.",
    )
    add_table(
        doc,
        ["pedestrian height in the original frame", "YOLO 640", "YOLO 1280", "Faster R-CNN MV3-320"],
        [
            ["shorter than 40 pixels", "12.9%", "47.4%", "2.1%"],
            ["40 to 80 pixels", "39.9%", "61.3%", "7.4%"],
            ["80 to 160 pixels", "49.0%", "59.4%", "20.4%"],
            ["160 pixels or taller", "74.4%", "80.9%", "52.4%"],
        ],
    )
    para(
        doc,
        "That table is the whole accuracy story of this project. Raising YOLO’s canvas from 640 "
        "to 1280 almost quadruples recall on the smallest people (12.9% → 47.4%) and jumps the "
        "40–80 pixel band from 40% to 61%. HOTA follows: 36.6 at 640 to 46.7 at 1280 on the guide "
        "slice, 36.3 to 41.3 as a seven-sequence mean. We also tried 960 as a middle point; it "
        "lands in between. Lowering ByteTrack’s score thresholds (bytetrack-low) so that weak "
        "boxes are allowed to start tracks changes TrackEval recall by about one point. The "
        "tracker cannot recover people the detector deleted. Frame skipping (run YOLO every "
        "second frame) makes the pipeline faster and destroys recall, as expected.",
    )
    para(
        doc,
        "Now look at Faster R-CNN MobileNet 320. Its canvas is 320 pixels on a side. That is "
        "half of YOLO-640 and a quarter of YOLO-1280. A 30-pixel person in a 1080p frame is "
        "almost erased. Height-bin recall is 2.1% under 40 pixels and 7.4% in 40–80. Even tall "
        "people are only detected about half the time. On top of that, MobileNetV3 is a cheap "
        "backbone: it was designed for phones, not for crowded MOT scenes. So we handicapped "
        "the two-stage family twice — tiny input, tiny backbone — in exchange for 16 FPS instead "
        "of 0.13 FPS. YOLO-nano at 1280 is still a one-stage nano model, but it is looking at "
        "enough pixels that far-field pedestrians survive. That is why YOLO “performs well” "
        "relative to the other detector we deploy: not because one-stage is always more accurate "
        "than two-stage, but because the live two-stage was shrunk until it could run, and "
        "shrinking the input is fatal on MOT17.",
    )
    para(
        doc,
        "The 30-frame MOT17-02 snapshot that looked like “23% recall at 93% precision” was this "
        "same failure mode, not a bug. Sequence 02 is a wide shot with many tiny people. YOLO-640 "
        "is confident about the few large people it sees (high precision) and blind to the crowd "
        "(low recall). YOLO-1280 is the fix. Faster R-CNN 320 is worse than YOLO-640 on the same "
        "crowd. Public FRCNN, computed offline at full two-stage quality, remains the cleaner "
        "box set, which is why its HOTA still leads our YOLO even though its recall is lower.",
    )

    heading(doc, "7. Why the tracker is not the hero, and why we still need it")
    para(
        doc,
        "ByteTrack and OC-SORT are both online association methods. They predict where each "
        "known person should be in the next frame (a Kalman filter on the box), then match new "
        "detections to those predictions. ByteTrack does this in two score bands: high-confidence "
        "boxes first, then leftover low-confidence boxes, which is how it holds IDs through "
        "brief misses. OC-SORT adds observation-centric tricks for occlusion. On our slice they "
        "are nearly tied. YOLO-1280 + OC-SORT is HOTA 47.0; the same boxes + ByteTrack is 46.7. "
        "YOLO-640 prefers ByteTrack by about two HOTA points. That is noise next to the ten-point "
        "jump from imgsz 640 to 1280, and it is nothing next to the 50-point gap from gold input "
        "to live YOLO. Gold input HOTA 97.3 means: if the boxes are perfect, these trackers "
        "almost do not lose IDs. The remaining error in the live pipeline is detection.",
    )
    para(
        doc,
        "That is also why online assertions are not accuracy. A1 (the box centre must not jump "
        "more than half its height), A2 (height/width in [1, 6]), and A3 (the count of people "
        "must not swing wildly) can all pass on a tracker that only ever saw three large people "
        "in the foreground. Our Faster R-CNN at HOTA 21 still has assertion pass rates in the "
        "mid-90s. On the Milestone 1 configs, assertion pass rate anti-correlates with HOTA "
        "(Spearman about −0.89) because A2 fails more often when recall is high: better detectors "
        "emit more truncated squat boxes at the image border. A 100% assertion pass with 25% "
        "recall means the few tracks that exist look like walking people, not that tracking is "
        "good. We still implement A1–A3, plus our extra A4 (the box must overlap the image), "
        "because they can run in production with no labels. They are a health signal, not a "
        "leaderboard.",
    )

    heading(doc, "8. Speed, serving, and why the “best” detector is not the one we deploy at the SLA")
    para(
        doc,
        "Accuracy is not the only number Milestone 2 cares about. A live service has a latency "
        "tail (p95 milliseconds per frame) and a target rate (frames per second), together called "
        "the SLA. We measured p95 at low load on one CPU core of YOLO-640 + ByteTrack: 63.7 ms. "
        "The guide sets the latency objective to twice that, 127.4 ms, and the target rate to "
        "four times the maximum rate that one replica can hold inside that objective. That target "
        "is 153.6 frames per second. One YOLO-640 replica holds about 34 frames per second inside "
        "the SLO. YOLO-1280 is slower per frame because the network is looking at four times the "
        "pixels; it holds about 8 frames per second per replica. Faster R-CNN 320 is not in the "
        "accuracy race, so it is not in the deploy race either.",
    )
    para(
        doc,
        "So the detector that is most accurate among the ones we serve (YOLO-1280) is not the "
        "detector you deploy if the contract is 153 frames per second. You would need on the "
        "order of twenty YOLO-1280 replicas to make the rate, versus five YOLO-640 replicas. "
        "At that load we deploy YOLO-640 + ByteTrack, five detect replicas times one core, one "
        "tracker replica, cost 6, HOTA 36.6. If the offered load is low, you deploy YOLO-1280 "
        "and take the extra ten HOTA points. “YOLO performs well” therefore has two meanings, "
        "and you must not mix them. Versus our live Faster R-CNN, YOLO wins on accuracy at every "
        "imgsz we tried, because of small-person recall. Versus the SLA, YOLO-640 wins on "
        "capacity. Versus the MOT17 public detector, YOLO-1280 is close on HOTA and worse on "
        "precision. Versus a perfect detector, everyone we serve is only halfway there, and the "
        "missing half is still detection, not tracking.",
    )
    para(
        doc,
        "ONNX and INT8 YOLO-640 stay within about one HOTA of PyTorch 640. They are runtime "
        "variants, not accuracy variants. They exist so a serving image can switch MODEL_NAME "
        "in MinIO without a rebuild, and so T6 can show whether graph optimization buys latency "
        "at constant HOTA. They do not change the small-person story. Frame-skip YOLO is a "
        "deliberate accuracy sacrifice for speed and should not be presented as a better detector.",
    )

    heading(doc, "9. How to say this in one breath")
    para(
        doc,
        "We built a three-stage MOT17 pipeline: detect people, keep their IDs, score HOTA on "
        "the guide’s labeled test slice. Detection is the bottleneck and the source of almost "
        "all error (gold-input HOTA 97 vs live YOLO 47). YOLO26n performs well against the other "
        "detector we can run on CPU — Faster R-CNN MobileNet 320 — because YOLO can be given a "
        "1280-pixel canvas and still finish in tens of milliseconds, and that canvas is what "
        "keeps 20-pixel pedestrians alive. The MobileNet Faster R-CNN was shrunk to 320 pixels "
        "to be runnable, and MOT17 punished that shrink. YOLO does not beat MOT17’s public "
        "Faster R-CNN boxes, which are more precise. At the SLA’s high target rate we deploy "
        "the faster YOLO-640, not the more accurate YOLO-1280. The tracker family is a one-point "
        "HOTA decision. Assertions are online health checks, not a replacement for HOTA. That "
        "is the whole system, from scratch, and every table in the results document is a "
        "measurement of one of those sentences.",
    )

    footer = doc.add_paragraph()
    run = footer.add_run(
        "Numbers: Guide v4 test slice unless noted. Height-binned recall is pooled over the "
        "seven Milestone 1 videos. Full tables and plots: CSE8001_Milestone2_All_Results.docx. "
        "Repository: https://github.com/Sreebhargavibalijaa/CSE8001---Object-Detection"
    )
    run.font.size = Pt(10)
    run.italic = True

    doc.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
