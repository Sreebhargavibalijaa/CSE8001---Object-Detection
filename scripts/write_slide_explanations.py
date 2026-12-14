"""~10-line explanation of each Milestone 2 slide, as a Word document."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "CSE8001_Milestone2_Slide_Explanations.docx"

SLIDES = [
    (
        "Slide 1 — A MOT pipeline is not a detector. It is a calibrated serving system.",
        "This opening is a declaration of genre: we are not unveiling a new neural architecture, and we did not fine-tune YOLO. Milestone 2 transmutes the Milestone 1 notebook into a live apparatus whose three quantities inhabit three different objects. Fidelity is HOTA on a frozen, labeled MOT17 slice. Latency is p95 milliseconds per frame under open-loop arrivals—frames keep coming whether or not the last one has returned. Cost is replica-cores: how many copies of a stage you instantiate, times how many CPU cores each copy may commandeer. The SLA is a dyad—a p95 latency covenant plus a target rate—not camera 30 FPS, not the girth of the weight file, and not INT8. If you conflate those ledgers (for instance, “we met the SLA because INT8 slimmed the model”), the remainder of the talk unravels. Close the slide: CPU-only, pretrained weights, no training.",
    ),
    (
        "Slide 2 — Almost all live error is detection, not association.",
        "Lay four HOTA figures on the table before any wiring diagram. Gold-input HOTA is 97.3: we nourish the tracker with human boxes and bypass detection, so this is the association ceiling of ByteTrack/OC-SORT on this slice. The guide baseline is 50.1: ByteTrack on MOT17’s public Faster R-CNN detection file—an artifact we do not serve. Our best live YOLO is 47.0 (imgsz 1280 + OC-SORT). Our live Faster R-CNN MobileNet-320 is 20.6. The gulf from 97 to 47 is detection. The hairline from 50 to 47 says YOLO approaches the official box file but does not surpass it. The chasm from 47 to 21 says YOLO plainly outruns the two-stage detector we can actually field on CPU. Hence swapping ByteTrack for OC-SORT cannot plug a fifty-point breach; enlarging YOLO’s canvas from 640 to 1280 can. Every later slide—variants, bottleneck, deploy—is a corollary of this ablation. All four numbers are TrackEval combined HOTA on MOT17-02/04/09-FRCNN second halves, 1,088 frames.",
    ),
    (
        "Slide 3 — Three stages, three kinds of state.",
        "Detection regards a single still and emits boxes. It is amnesiac: two frames may run on two machines without a whisper between them. That is why detect is a Kubernetes Deployment. Tracking transmutes a stream of boxes into durable identities. ByteTrack and OC-SORT keep a Kalman filter and a lost-track buffer in RAM per stream, so frame 10 and frame 11 of one video must alight on the same process, in order. That is why track is a StatefulSet with sticky routing. Evaluation juxtaposes IDs with ground truth and yields HOTA plus label-free assertions; it is not a user-facing replica. The atom of work is one frame of one stream, not a whole reel. MOT17 is recorded at 30 FPS; that is the camera’s temperament, not a vow our CPU can keep. Fuse the three stages into one binary and you cannot scale the sluggish one alone, cache detections while profiling the tracker, or attribute blame with any precision.",
    ),
    (
        "Slide 4 — Accuracy is comparable only on a frozen slice.",
        "Public MOT17 test bears no labels, so every HOTA we publish is on train video under the course partition. The guide locks three static-camera sequences—MOT17-02, 04, and 09, FRCNN folders. Each clip is bisected at half length: the first half is development (tune thresholds there only); the second is test (report only those figures). Frame IDs in the trimmed clips are renumbered from 1. That is 1,087 development frames and 1,088 test frames. File hashes reside in eval_slices/manifest.json so the slice cannot quietly migrate. MOT17 also ships DPM and SDP copies of the same pixels; using all three would treble the labor without a new street. Milestone 1 used seven full videos and an unweighted mean—a different estimand than TrackEval’s combined HOTA on the guide slice. We report both; later comparisons use the guide slice only. In short: freeze the yardstick, then measure.",
    ),
    (
        "Slide 5 — HOTA is the objective. Assertions are a health signal.",
        "HOTA jointly scores detection accuracy, association accuracy, and localization—the trinity the literature actually cares about. MOTA is dominated by false positives and misses and can look hale while identities churn. IDF1 dwells on identity. Assertions A1, A2, A3 are label-free sanity checks: the box must not leap more than half its height; height/width must lie in [1, 6]; the census of people must not lurch wildly. A frame passes only if all three pass. They can run in production with no ground truth, which is why Prometheus scrapes them. They are not HOTA. On twelve Milestone 1 configs, Spearman ρ(HOTA, assertion pass rate) is about minus 0.89—they rank configurations the wrong way round. A2 fails more when recall is high, because better detectors emit truncated, squat boxes at the image verge. A 100 percent assertion pass with 25 percent recall means the few tracks that exist look like walking people, not that tracking is good. Detector precision and recall at IoU 0.5, computed before the tracker, separate “YOLO never beheld the person” from “the tracker discarded the box.” In this pipeline the first sentence is almost always the true one.",
    ),
    (
        "Slide 6 — A detector–tracker pair without baselines is a slogan.",
        "The guide insists on two reference points, and rightly so: a naked HOTA is a slogan in search of a denominator. The baseline is ByteTrack with default thresholds on MOT17’s public FRCNN detections: HOTA 50.1, detector precision about 90 percent, recall about 46 percent. That file is an offline box dump from a heavy two-stage detector. It is not the MobileNet Faster R-CNN we serve. It answers whether our YOLO stack actually eclipses what the benchmark already ships. It does not; 47.0 is close but beneath 50.1. The gold-input ablation feeds ground-truth pedestrian boxes to the tracker and skips detection: HOTA 97.3, almost no ID switches. The method is prescribed; the 97.3 is ours. Interpretation: association is not the scientific bottleneck on this slice. Any design that lavished complexity on the tracker instead of on recall would be a misallocation. Never say “Faster R-CNN HOTA 50” and “Faster R-CNN HOTA 21” in one breath without naming public boxes versus MobileNet-320.",
    ),
    (
        "Slide 7 — MOT17 pedestrians die in the letterbox, not in the tracker.",
        "This is the mechanistic reason YOLO-1280 outpaces the other detector we can run. MOT17 frames are often 1920 by 1080. A far-field pedestrian may be 20 to 40 pixels tall—a smudge with a gait. Detectors do not behold that image natively; they letterbox it onto a square canvas called imgsz. At 640, that person occupies a handful of pixels. A COCO-pretrained nano YOLO simply does not fire. No box means the tracker cannot conjure an ID from thin air. Height-binned detection recall on seven videos: under 40 pixels, YOLO-640 is 12.9 percent, YOLO-1280 is 47.4 percent, Faster R-CNN MobileNet-320 is 2.1 percent. Raising imgsz from 640 to 1280 almost quadruples small-person recall and lifts guide-slice HOTA from 36.6 to 46.7. Lowering ByteTrack thresholds moves recall by about one point—a rounding error beside the canvas. The tracker cannot resurrect deletions. We replaced ResNet-50 Faster R-CNN (about 0.13 FPS, eleven hours for a sweep) with MobileNet-320 (about 16 FPS). We hamstrung the two-stage family to make it runnable, and MOT17 punished the 320-pixel canvas. YOLO “wins” among served models because we can afford a 1280 canvas on CPU, not because one-stage is universally more accurate than two-stage.",
    ),
    (
        "Slide 8 — YOLO finds more people. Public FRCNN is cleaner. HOTA is both.",
        "Do not claim YOLO is the sovereign detector on MOT17. Claim the precise thing. YOLO-1280 recall is 64.5 percent versus 45.7 percent for the public FRCNN file, so YOLO finds more labeled people. Its precision is 28.7 percent versus 90.2 percent, so it also rains down a carnival of junk boxes. (If HOTA were a dinner party, YOLO-1280 invites everyone and half of them are lampposts.) HOTA punishes both misses and clutter; that is why 64 percent recall can still lose to 50.1 HOTA. YOLO-640 sits at HOTA 36.6: swifter, fewer small people. Live MobileNet Faster R-CNN is HOTA 20.6 with both meagre recall and meagre precision; MOTA is near zero. Gold remains 97.3. So: YOLO is the best thing we can serve; it is not better than the MOT17 public detector; our live two-stage is not a MOT17-grade Faster R-CNN. If a questioner asks “is YOLO SOTA?”, the answer is no. It is the best deployable detector in this CPU stack.",
    ),
    (
        "Slide 9 — “YOLO” is not an operating point. A registry is.",
        "T2 requires at least four variants per scalable stage, lodged in MinIO with name, version, provenance, size on disk, and offline HOTA. Detection is scalable; tracking is scalable; evaluate is not. We registered YOLO-640, YOLO-1280, frame-skip, ONNX, and INT8 on detect, and ByteTrack, ByteTrack-low, ByteTrack-long, and OC-SORT on track. The serving image loads MODEL_NAME from the registry. Changing a variant is an environment variable, not a Docker rebuild—a costume change, not a new actor. ONNX Runtime is graph optimization on CPU; INT8 is dynamic quantization of MatMul/Gemm, not a full ConvInteger graph, and not TensorRT (no NVIDIA GPU). ONNX and INT8 linger within about one HOTA of PyTorch-640. They are latency cousins at nearly constant accuracy. They are not how you meet the SLA. Frame-skip is a deliberate recall sacrifice. Quantization is a variant, not a covenant, and not “defining storage of the model to a metric.”",
    ),
    (
        "Slide 10 — gRPC plus a queue, with sticky identity for video.",
        "Each stage is its own container and gRPC service: Detector.Detect, Tracker.Track, Evaluator.Evaluate. Why gRPC? The guide mandates a typed RPC between stages, and Protobuf is a leaner courier than JSON for JPEG frames and box lists. Four serving canons. First, weights come from MinIO via MODEL_NAME and MODEL_VERSION; the image tag mot17-serve:local does not change. Second, a batcher holds requests until BATCH_SIZE or BATCH_TIMEOUT. On CPU YOLO a “batch” is often sequential inference plus waiting for the timeout; do not recite GPU folklore. Third, each process exposes Prometheus /metrics: request count, latency histogram, queue length, current batch size, assertion pass/fail. Those series are the only honest way to read p50/p95/p99 after the fact. Fourth, video identity: the gateway hashes md5 of stream_id modulo the number of tracker replicas onto track-N.track.mot17.svc.cluster.local. A live run printed MOT17-02-DPM going to track-0. Inside a batched Track RPC, frames are re-sorted by stream and frame id. Scale the tracker between videos, never mid-stream, or Kalman state amnesia sets in and HOTA collapses for a reason that has nothing to do with YOLO.",
    ),
    (
        "Slide 11 — p95 is not one cause. Split the clock.",
        "End-to-end latency of a frame has three strata we log on every request. Queueing is waiting in the batcher or behind another in-flight batch; it swells as offered load approaches capacity, and it is exactly the term a closed-loop client declines to measure. Inference is the YOLO forward pass or the Kalman update; for YOLO it depends on imgsz, runtime, and threads, for the tracker it depends on how many boxes the detector just emitted. Serialization and decode is JPEG to array and protobuf copy—a few milliseconds on this CPU path. p50 is the typical frame; p95 and p99 are the tail the SLA actually underwrites. A stage is the bottleneck if its queue plus infer dominate the sum, and if adding replicas there raises the maximum rate at which p95 still meets the SLO. That stage is detect. The tracker is a few milliseconds—practically a rounding error with a Kalman filter. Scaling track replicas does not redeem a missed SLA. Giving one replica two cores is not twice one core, because YOLO26n on CPU is only weakly parallel inside a single predict call. (Buying a second core and expecting a double espresso is how you discover the machine was already sipping.)",
    ),
    (
        "Slide 12 — Cameras do not wait. The generator must not wait either.",
        "A closed-loop client sends frame i+1 only after frame i returns. The number of requests in the system is then bounded by the number of client threads, often one. A queue cannot grow because the client stops offering work. Measured latency collapses toward service time, throughput looks like one over mean service, and the system looks faster than it is—rather like timing a restaurant by asking the waiter to seat you only when a table is free, then bragging about “no queue.” That is the wrong experiment for video: cameras do not wait. An open-loop generator schedules request i at t0 plus i divided by lambda, whether or not earlier calls returned. If lambda exceeds the service rate, a queue builds and p95 detonates. That detonation is the signal to scale. Little’s law, L equals lambda times W, is the accounting identity. Requests are drawn from the labeled Guide test-slice pool so accuracy under load uses the same ground truth as offline. When the pool is exhausted we cycle with a new stream_id so tracker memory resets and TrackEval still has labels.",
    ),
    (
        "Slide 13 — Latency objective times target rate. Calibrated so one replica cannot win.",
        "An SLA here is not “as fast as possible” and not “30 FPS because the camera said so.” It is a pair of terms. We pick a reference: YOLO-640 plus ByteTrack, batch 1, one replica, one CPU core. At very low load, p95 is L0 equals 63.7 milliseconds; queueing is near zero, so this is service time. The latency SLO is twice L0, 127.4 milliseconds: some queueing is tolerated, not collapse. T0 is the highest open-loop rate at which p95 still stays inside that SLO on that one replica: 38.4 frames per second. The SLA target rate is four times T0: 153.6 frames per second. Meeting 4×T0 requires more than one replica; that is the point of the ritual. A latency bound with no rate is trivial. A rate with no latency bound is trivial. p95 is used instead of the mean because a detector that is 20 ms usually and 2 s occasionally has a fine mean and a shattered tracker. Do not say we defined model storage to a metric and reached it by quantization. Quantization is T2. This slide is T5.",
    ),
    (
        "Slide 14 — 96 measured points. Accuracy is invariant to replica count.",
        "T6 sweeps each scalable stage over at least four variants, four resource configurations, and batch sizes 1, 4, and 8. Cost is replicas times CPU cores per replica—the currency of the Pareto. For each point we report p50, p95, p99, the highest open-loop rate whose p95 still meets the SLO, and HOTA. Accuracy is a property of the variant. It must not budge when you add replicas. If it does, you scored different frames, reset tracker state inconsistently, or leaked labels. YOLO-640 batch-1 holds about 34 frames per second per replica inside the SLO. YOLO-1280 holds about 8, because it contemplates four times the pixels. The tracker is a few milliseconds; when we profile it we reuse cached detections rather than re-running YOLO. Ceiling of 153.6 divided by 34.3 is five detect replicas of YOLO-640. That arithmetic is the deploy slide, already written in the T6 table.",
    ),
    (
        "Slide 15 — Accuracy versus p95: horizontal bands mean HOTA is not a replica effect.",
        "This is one of the three required plots. Each point is a T6 measurement. Read it as a negative result that is scientifically felicitous. Points of the same detector variant sit on a horizontal band of constant HOTA and fan left–right as p95 changes with replicas, cores, and batch. That is what “accuracy does not depend on replica count” looks like when it is true. If the same color fanned up and down in HOTA, halt: the harness is compromised. The interesting movement is vertical, across variants: imgsz 640 versus 960 versus 1280. Walk a finger along one color in the oral and say: latency migrated, HOTA did not. Then walk up the page and say: changing the canvas moved HOTA. That is the difference between a systems knob and an accuracy lever.",
    ),
    (
        "Slide 16 — Accuracy versus max SLO throughput: the capacity price of 1280.",
        "The x-axis is not raw FPS. It is the highest open-loop rate at which p95 still stays under 127 milliseconds—capacity under contract. YOLO-640 sits to the right: more throughput, less HOTA. YOLO-1280 sits up and left: more HOTA, less throughput. That cloud is the trade-off the SLA will force you to pick from. You are not allowed to quietly retune the SLO to “whatever 1280 can do on one core,” because then every team would pick a contract their favorite model already meets. The SLO is inherited from the 640 reference configuration. That is not unfair; it is one covenant for the pipeline. This plot is why the deploy recommendation is YOLO-640 at the target rate even though YOLO-1280 is more accurate: we are buying capacity, not a prettier canvas.",
    ),
    (
        "Slide 17 — At 4×T0, zero of the 1–4 replica live points meet the SLA.",
        "The Pareto plot is T7. Each live point is an end-to-end detect-plus-track configuration run at the SLA target rate, plotted by cost (replica-cores) and HOTA. Gold-input at about 97 HOTA is drawn as an ablation, not as a detector you can serve; do not seat it on the deploy frontier. Among live 1-replica and 2-replica topologies, none keep p95 under 127 milliseconds at 153.6 frames per second. Latency goes to seconds because the queue detonates, not because ByteTrack is inept. That is evidence the target is doing its job. T6 already told us why: 153.6 divided by 34 is about five YOLO-640 detect replicas. Two and even four replicas are still under-provisioned. Meeting the SLA is a property of detect replica count and detector service time, not of the tracker family.",
    ),
    (
        "Slide 18 — “Optimal” is a function of load. Upstream barely changes downstream.",
        "The guide poses two oral questions. First: do multiple configurations meet the SLA, and is there one optimum? At 153.6 frames per second, not among the 1–4 replica live points. At T0, about 38 frames per second, several cheap 640-class points meet the SLO, and YOLO-1280 becomes feasible if you add replicas. So “best” is an argmax over offered load, not a single row in a spreadsheet. If lambda is the SLA target, pick capacity (YOLO-640, scale detect). If lambda is low and HOTA is the objective, pick YOLO-1280. Second: does the upstream detector change the best tracker? Weakly. YOLO-640 prefers ByteTrack; YOLO-1280 prefers OC-SORT, by about one HOTA point. Changing imgsz is about plus ten HOTA. The stages are not strongly informationally entangled. Detection dominates. That is the opposite of a pipeline where the ASR model family flips the best punctuation model. Novelty, if they ask: assertions anti-correlate with HOTA (ρ ≈ −0.89); they are a health signal, not a leaderboard.",
    ),
    (
        "Slide 19 — At the SLA target: buy detect replicas, not a bigger canvas.",
        "This is the sentence the report must end with. Contract: p95 at most 127 milliseconds at 153.6 frames per second. Deploy YOLO26n-pt-imgsz640 on five detect replicas, one CPU core each, batch 1. Track ByteTrack on one replica, one core. Cost is six replica-cores. Guide-slice HOTA is 36.6. Scale with ./scripts/scale_stage.sh detect 5, not by clicking the dashboard—scripted scale is a reproducible act; a click is an anecdote. YOLO-1280 would need on the order of twenty replicas for the same rate, so it is not a latency-feasible accuracy upgrade at this SLA. If offered load drops to T0, deploy YOLO-1280 plus OC-SORT at cost 2 and take HOTA 47.0. What we refuse: scaling the tracker mid-stream, rebuilding the image to change MODEL_NAME, calling INT8 the SLA, and any training. Change variant with kubectl set env on the detect Deployment.",
    ),
    (
        "Slide 20 — Four claims, all measured. What Milestone 3 should consume.",
        "Close on four sentences, each underwritten by a table. One: error is detection; gold 97 versus live 47; tracker family is about one HOTA. Two: small people are an imgsz problem; 640 to 1280 is the accuracy lever; 320-pixel Faster R-CNN is a hamstrung two-stage, not a proof that two-stage fails. Three: the SLA is the pair 127 milliseconds and 153.6 frames per second, measured open-loop; one replica cannot meet it; quantization is not the contract. Four: the optimum depends on load; at the target rate deploy YOLO-640 times five; at low load deploy YOLO-1280; HOTA must not move with replica count. Milestone 3’s optimizer should take the T6 and T7 tables as the feasible set—HOTA, p95, max SLO throughput, cost—and must not treat assertion pass rate as the objective. Repository: github.com/Sreebhargavibalijaa/CSE8001---Object-Detection.",
    ),
]


def para(doc, text, size=12, space_after=8, bold=False, italic=False, center=False):
    p = doc.add_paragraph()
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.3
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
    return p


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = Inches(0.85)
    sec.right_margin = Inches(0.85)
    sec.top_margin = Inches(0.8)
    sec.bottom_margin = Inches(0.8)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("CSE 8001 Milestone 2 — what to say on each slide")
    r.bold = True
    r.font.size = Pt(20)

    para(
        doc,
        "Companion to CSE8001_Milestone2_Presentation.pptx (20 slides). "
        "About ten lines per slide, written so you can borrow the phrasing in the oral. "
        "Three light asides sit in the middle (slides 8, 11, 12). "
        "No training. CPU-only. SLA is (p95, rate), not quantization.",
        size=11,
        italic=True,
        center=True,
        space_after=16,
    )

    for i, (title, body) in enumerate(SLIDES, start=1):
        heading = doc.add_heading(title, level=1)
        for run in heading.runs:
            run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        para(doc, body, size=12, space_after=16)

    para(
        doc,
        "Full numbers: CSE8001_Milestone2_All_Results.docx. "
        "From-scratch theory: CSE8001_Milestone2_From_Scratch_Theory.docx. "
        "Repo: https://github.com/Sreebhargavibalijaa/CSE8001---Object-Detection",
        size=11,
        italic=True,
        space_after=0,
    )

    doc.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
