"""Analysis for M3: T3 ID switches, T4 metrics and plots, B2 drift report.

    python -m m3.analyze --trace ramp
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "mot_pipeline (Object_Detection + Tracking)"
sys.path[:0] = [str(ROOT), str(PIPELINE)]

RUNS = ROOT / "runs"
OUT_DOCS = ROOT / "docs" / "m3"
OUT_PLOTS = ROOT / "docs" / "plots"
MODES = ("optimizer", "static-high", "static-low")
LABELS = {"optimizer": "Optimizer (T3)", "static-high": "Static high accuracy (1280 px)",
          "static-low": "Static low cost (640 px x5)"}
WINDOW = 100


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(value):
    return None if value in (None, "", "None") else float(value)


def read_log(run_dir):
    path = Path(run_dir) / "optimizer_log.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def applied_events(log):
    return [e["apply"] for e in log if e.get("event") == "interval" and e.get("apply", {}).get("kind")
            not in (None, "none")]


# TrackEval helpers
def _trackeval_data(sequence, tracks_path, start, end):
    """TrackEval input for frames start..end-1."""
    import trackeval
    with tempfile.TemporaryDirectory(prefix="m3-trackeval-") as stage:
        prediction = Path(stage) / "input" / "data" / f"{sequence.name}.txt"
        prediction.parent.mkdir(parents=True)
        shutil.copyfile(tracks_path, prediction)
        dataset = trackeval.datasets.MotChallenge2DBox({
            "GT_FOLDER": str(sequence.directory.parent), "TRACKERS_FOLDER": stage,
            "OUTPUT_FOLDER": stage, "TRACKERS_TO_EVAL": ["input"], "TRACKER_SUB_FOLDER": "data",
            "CLASSES_TO_EVAL": ["pedestrian"], "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train",
            "SKIP_SPLIT_FOL": True, "SEQ_INFO": {sequence.name: sequence.seq_length},
            "DO_PREPROC": True, "PRINT_CONFIG": False,
        })
        raw = dataset.get_raw_seq_data("input", sequence.name)
        for key, value in raw.items():
            if isinstance(value, list):
                raw[key] = value[start - 1:end - 1]
        raw["num_timesteps"] = end - start
        return dataset.get_preprocessed_seq_data(raw, "pedestrian")


def window_idsw(sequence, tracks_path, start, end):
    import trackeval
    clear = trackeval.metrics.CLEAR({"PRINT_CONFIG": False}).eval_sequence(
        _trackeval_data(sequence, tracks_path, start, end))
    return int(clear["IDSW"]), int(clear["CLR_TP"] + clear["CLR_FN"])


def dataset_root(name):
    from slices import slice_dataset_root
    return ROOT / "MOT17" if name == "mot17" else slice_dataset_root("test")


def served_accuracy(run_dir, meta, only_root=None):
    from common import load_sequence
    from evaluate import combine_trackeval, tracking_metrics_raw
    per_segment = {}
    for seg in meta["segments"]:
        if only_root and seg.get("root", "test_slice") != only_root:
            continue
        sequence = load_sequence(dataset_root(seg.get("root", "test_slice")), seg["sequence"])
        _, raw = tracking_metrics_raw(sequence, Path(run_dir) / "tracks" / seg["file"],
                                      max_frames=int(seg["last_frame"]))
        per_segment[f"{seg['sequence']}#r{seg['replay']}"] = raw
    return combine_trackeval(per_segment) if per_segment else {}


def breakdown(run_dir):
    """Latency split: detector, tracker and end to end."""
    meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    frames = read_csv(Path(run_dir) / "frames.csv")
    ok = [f for f in frames if f["status"] == "ok"]

    def q(values, p):
        values = sorted(values)
        return round(1000 * values[min(len(values) - 1, int(p * len(values)))]) if values else None

    det = [num(f["t_det"]) - num(f["t_sched"]) for f in ok]
    trk = [num(f["t_track"]) - num(f["t_det"]) for f in ok]
    e2e = [num(f["latency_s"]) for f in ok]
    out = {"frames": len(frames), "ok": len(ok), "timeouts": sum(f["status"] == "timeout" for f in frames),
           "within_slo_pct": round(100.0 * sum(int(f["within_slo"]) for f in frames) / max(1, len(frames)), 1),
           "detect_p50_ms": q(det, .5), "detect_p95_ms": q(det, .95),
           "tracker_p50_ms": q(trk, .5), "tracker_p95_ms": q(trk, .95),
           "e2e_p50_ms": q(e2e, .5), "e2e_p95_ms": q(e2e, .95), "slo_ms": round(meta["slo_s"] * 1000)}
    return out


# per-run metrics
def run_metrics(run_dir):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    frames = read_csv(run_dir / "frames.csv")
    timeline = read_csv(run_dir / "timeline.csv")
    statuses = Counter(f["status"] for f in frames)
    ok = [f for f in frames if f["status"] == "ok"]
    deadline = float(meta.get("deadline_s", 1.0))
    # timeouts count as the deadline
    lat = sorted([num(f["latency_s"]) for f in ok] + [deadline] * (len(frames) - len(ok)))
    cost = det_cost = 0.0
    prev_t = 0.0
    end_s = float((meta.get("trace") or {}).get("total_s") or float("inf"))
    for row in timeline:
        t = num(row["t"]) or 0.0
        if t > end_s + 1.0:  # skip the cooldown after the trace
            break
        cost += (num(row.get("cores_in_use")) or 0.0) * (t - prev_t)
        det_cost += (num(row.get("detector_cores")) or 0.0) * (t - prev_t)
        prev_t = t
    events = [e for e in applied_events(read_log(run_dir))
              if e.get("t_start", 0) - meta.get("t0_wall", 0) <= end_s]
    after = len(applied_events(read_log(run_dir))) - len(events)
    acc = served_accuracy(run_dir, meta)
    return {
        "run": run_dir.name, "mode": meta.get("mode"), "frames": len(frames),
        "slo_attainment_pct": 100.0 * sum(int(f["within_slo"]) for f in frames) / max(1, len(frames)),
        "timeouts_pct": 100.0 * statuses.get("timeout", 0) / max(1, len(frames)),
        "errors": statuses.get("error", 0),
        "p95_latency_ms": None if not lat else 1000 * lat[min(len(lat) - 1, int(0.95 * len(lat)))],
        "cost_core_s": cost, "detector_cost_core_s": det_cost,
        "hota_served": acc.get("HOTA"), "mota_served": acc.get("MOTA"), "idf1_served": acc.get("IDF1"),
        "idsw_total": acc.get("IDSW"),
        "frames_1280_pct": 100.0 * sum(1 for f in ok if f["resolution"] == "1280") / max(1, len(ok)),
        "reconfigurations": len(events),
        "resolution_switches": sum(1 for e in events if e["kind"] == "switch"),
        "reconfigurations_after_trace": after,
        "duration_s": prev_t,
    }


def switch_idsw(run_dir):
    """ID switches in the 100 frames before and after each resolution switch."""
    from common import load_sequence
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    switches = [e for e in applied_events(read_log(run_dir)) if e["kind"] == "switch"]
    if not switches:
        return []
    frames = read_csv(run_dir / "frames.csv")
    by_segment = {}
    for f in frames:
        by_segment.setdefault((f["sequence"], int(f["replay"])), []).append(f)
    for rows in by_segment.values():
        rows.sort(key=lambda f: int(f["frame_id"]))
    last = {(s["sequence"], int(s["replay"])): (int(s["last_frame"]), s["file"]) for s in meta["segments"]}
    roots = {s["sequence"]: s.get("root", "test_slice") for s in meta["segments"]}
    sequences = {}
    out = []
    for number, event in enumerate(switches, 1):
        rel = event["t_redirect"] - meta["t0_wall"]
        new = str(event["to"][0])
        row = {"switch": number, "t_s": round(rel, 1), "from": f"{event['from'][0]} x{event['from'][1]}",
               "to": f"{new} x{event['to'][1]}", "streams": 0, "frames_before": 0, "frames_after": 0,
               "idsw_before": 0, "idsw_after": 0, "gt_boxes_before": 0, "gt_boxes_after": 0}
        for key, rows in by_segment.items():
            k = next((i for i, f in enumerate(rows) if f["status"] == "ok" and f["resolution"] == new
                      and (num(f["t_det"]) or 0) >= rel), None)
            if not k:
                continue
            if all(f["resolution"] == new for f in rows[max(0, k - WINDOW):k] if f["status"] == "ok"):
                continue
            fid = int(rows[k]["frame_id"])
            last_frame, file = last[key]
            start_b, end_a = max(1, fid - WINDOW), min(last_frame + 1, fid + WINDOW)
            if key[0] not in sequences:
                sequences[key[0]] = load_sequence(dataset_root(roots[key[0]]), key[0])
            path = run_dir / "tracks" / file
            ib, gb = window_idsw(sequences[key[0]], path, start_b, fid)
            ia, ga = window_idsw(sequences[key[0]], path, fid, end_a)
            row["streams"] += 1
            row["frames_before"] += fid - start_b
            row["frames_after"] += end_a - fid
            row["idsw_before"] += ib
            row["idsw_after"] += ia
            row["gt_boxes_before"] += gb
            row["gt_boxes_after"] += ga
        out.append(row)
    return out


# plots and tables
def plot_runs(run_dirs, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [Path(r) for r in run_dirs if (Path(r) / "timeline.csv").is_file()]
    fig, axes = plt.subplots(4, len(runs), figsize=(5.2 * len(runs), 10.5), sharex=True, sharey="row",
                             squeeze=False)
    top_cores = 1.0
    for col, run_dir in enumerate(runs):
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        tl = read_csv(run_dir / "timeline.csv")
        t = [num(r["t"]) for r in tl]
        offered = [num(r["offered_fps"]) or 0 for r in tl]
        smooth = [sum(offered[max(0, i - 5):i + 5]) / len(offered[max(0, i - 5):i + 5]) for i in range(len(offered))]
        ax = axes[0][col]
        if meta.get("rate_curve"):
            ax.plot(*zip(*meta["rate_curve"]), color="0.6", lw=1, ls="--", label="trace rate")
        ax.plot(t, smooth, color="tab:blue", lw=1.5, label="offered (10 s centred mean)")
        ax.set_title(run_label(meta, run_dir.name), fontsize=10)
        res = [num(r.get("active_resolution")) for r in tl]
        axes[1][col].step(t, res, where="post", color="tab:purple")
        axes[1][col].set_yticks([640, 1280])
        axes[1][col].set_ylim(500, 1420)
        p95 = [num(r.get("p95_ms_10s")) for r in tl]
        axes[2][col].plot(t, p95, color="tab:red", lw=1.2, label="p95, 10 s window (timeouts = deadline)")
        axes[2][col].axhline(meta["slo_s"] * 1000, color="k", ls=":", lw=1, label="SLO")
        axes[2][col].set_yscale("log")
        cores = [num(r.get("cores_in_use")) for r in tl]
        axes[3][col].step(t, cores, where="post", color="tab:green")
        top_cores = max([top_cores] + [c for c in cores if c is not None])
        axes[3][col].set_xlabel("time (s)")
        end_s = float((meta.get("trace") or {}).get("total_s") or 0)
        if end_s and t and t[-1] > end_s + 2:
            for row in axes:
                row[col].axvspan(end_s, t[-1], color="0.9", zorder=0)
            axes[0][col].text(end_s + 2, axes[0][col].get_ylim()[1] * 0.9, "after\ntrace", fontsize=7, color="0.4")
        for event in applied_events(read_log(run_dir)):
            if event["kind"] == "switch":
                for row in axes:
                    row[col].axvline(event["t_redirect"] - meta["t0_wall"], color="tab:orange", lw=0.8, alpha=0.6)
        if col == 0:
            axes[0][0].set_ylabel("frames/s")
            axes[1][0].set_ylabel("active resolution (px)")
            axes[2][0].set_ylabel("p95 latency (ms)")
            axes[3][0].set_ylabel("cores in use")
            axes[0][0].legend(fontsize=8, loc="upper left")
            axes[2][0].legend(fontsize=8, loc="upper left")
    # set the y range after all runs are drawn so no run is cut off
    axes[3][0].set_ylim(0, top_cores * 1.1)
    fig.suptitle(title + "   (orange lines: resolution switches)", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def run_label(meta, fallback):
    mode, config = meta.get("mode"), meta.get("initial_config")
    if mode == "static-high" and config:
        return f"Static high accuracy (1280 px x{config[1]})"
    if mode == "static-low" and config:
        return f"Static low cost (640 px x{config[1]})"
    return LABELS.get(mode, fallback)


def fmt(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def drift_report(run_dir, docs=OUT_DOCS, plots=OUT_PLOTS):
    """B2: assertion pass rate and HOTA before and after the switch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    switch_s = float(meta["trace"]["switch_s"])
    frames = read_csv(run_dir / "frames.csv")
    phases = {}
    for name, root, keep in (("static camera (02, 04, 09)", "test_slice", lambda t: t < switch_s),
                             ("moving camera (05, 10, 11, 13)", "mot17", lambda t: t >= switch_s)):
        rows = [f for f in frames if keep(num(f["t_sched"]))]
        checked = sum(int(f["shape_checked"] or 0) for f in rows)
        passed = sum(int(f["shape_passed"] or 0) for f in rows)
        acc = served_accuracy(run_dir, meta, only_root=root)
        served = [f for f in rows if f["status"] == "ok"]
        phases[name] = {"frames": len(rows), "boxes_checked": checked,
                        "frames_1280_pct": 100.0 * sum(f["resolution"] == "1280" for f in served) / max(1, len(served)),
                        "assertion_pass_pct": 100.0 * passed / max(1, checked),
                        "slo_attainment_pct": 100.0 * sum(int(f["within_slo"]) for f in rows) / max(1, len(rows)),
                        "hota": acc.get("HOTA"), "mota": acc.get("MOTA"), "idf1": acc.get("IDF1")}
    bins = {}
    for f in frames:
        b = int(num(f["t_sched"]) // 10) * 10
        c, p = bins.get(b, (0, 0))
        bins[b] = (c + int(f["shape_checked"] or 0), p + int(f["shape_passed"] or 0))
    series = sorted((b + 5, 100.0 * p / c) for b, (c, p) in bins.items() if c)
    docs.mkdir(parents=True, exist_ok=True)
    mode = meta.get("mode", "?")
    config = meta.get("initial_config") or []
    setup = (f"fixed {config[0]} px x{config[1]}, no reconfiguration" if mode.startswith("static") and len(config) == 2
             else f"{mode} run (resolution and replicas may change)")
    (docs / "b2_drift.json").write_text(json.dumps({"run": run_dir.name, "setup": setup, "switch_s": switch_s,
                                                     "phases": phases, "pass_rate_10s": series}, indent=2) + "\n",
                                         encoding="utf-8")
    names = list(phases)
    a, b = phases[names[0]], phases[names[1]]
    lines = [f"B2 drift ({run_dir.name}: {setup}): steady 0.5 x C1, static-camera streams, then "
             "moving-camera streams from the halfway point", "",
             "| Phase | Frames | Frames at 1280 px (%) | Boxes checked | Box-shape assertion pass (%) | HOTA | MOTA "
             "| IDF1 | SLO attainment (%) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, p in phases.items():
        lines.append(f"| {name} | {p['frames']} | {fmt(p['frames_1280_pct'])} | {p['boxes_checked']} "
                     f"| {fmt(p['assertion_pass_pct'])} | {fmt(p['hota'])} | {fmt(p['mota'])} | {fmt(p['idf1'])} "
                     f"| {fmt(p['slo_attainment_pct'])} |")
    if a["hota"] is not None and b["hota"] is not None:
        lines += ["", f"Change after the switch: assertion pass rate {b['assertion_pass_pct'] - a['assertion_pass_pct']:+.1f} "
                      f"points, HOTA {b['hota'] - a['hota']:+.1f} points."]
    (docs / "b2_drift.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    if series:
        ax.plot(*zip(*series), color="tab:blue", marker="o", ms=3)
    ax.axvline(switch_s, color="tab:orange", ls="--", label="switch to moving-camera streams")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("box-shape assertion pass rate (%)")
    ax.set_title("Label-free assertion, 10 s bins (border-cut boxes exempt)", fontsize=10)
    ax.legend(fontsize=8)
    x = range(2)
    bx.bar([i - 0.2 for i in x], [a["assertion_pass_pct"], b["assertion_pass_pct"]], 0.4, label="assertion pass (%)")
    bx.bar([i + 0.2 for i in x], [a["hota"] or 0, b["hota"] or 0], 0.4, label="HOTA")
    bx.set_xticks(list(x), ["static camera", "moving camera"])
    bx.set_title("Before vs after the switch", fontsize=10)
    bx.legend(fontsize=8)
    fig.tight_layout()
    plots.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots / "m3_b2_drift.png", dpi=130)
    plt.close(fig)
    return phases


def analyze(trace="ramp", runs_root=RUNS, docs=OUT_DOCS, plots=OUT_PLOTS):
    from m3 import figures
    for path in figures.all_figures():
        print(f"wrote {path}")
    if trace == "drift":
        # prefer the fixed 640 px x5 run (only the camera changes)
        candidates = [Path(runs_root) / f"drift_{mode}" for mode in ("static-low", "optimizer")]
        run_dir = next((r for r in candidates if (r / "frames.csv").is_file()), None)
        if run_dir is None:
            raise SystemExit(f"no drift run under {runs_root}")
        return drift_report(run_dir, docs, plots)
    run_dirs = [Path(runs_root) / f"{trace}_{mode}" for mode in MODES]
    present = [r for r in run_dirs if (r / "frames.csv").is_file()]
    if not present:
        raise SystemExit(f"no runs found under {runs_root} for trace {trace}")
    rows = [run_metrics(r) for r in present]
    for r, run_dir in zip(rows, present):
        r["label"] = run_label(json.loads((run_dir / "meta.json").read_text(encoding="utf-8")), r["run"])
    docs.mkdir(parents=True, exist_ok=True)
    (docs / f"t4_{trace}_summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    lines = [f"T4 ({trace} trace): one run per configuration on the same seeded trace", "",
             "| Run | SLO attainment (%) | Cost (core-s) | Detector cost (core-s) | HOTA on served frames "
             "| Reconfigurations (switches) | Timeouts (%) | p95 latency (ms, timeouts = deadline) | Frames at 1280 px (%) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['label']} | {fmt(r['slo_attainment_pct'])} | {fmt(r['cost_core_s'], 0)} "
                     f"| {fmt(r['detector_cost_core_s'], 0)} | {fmt(r['hota_served'])} "
                     f"| {r['reconfigurations']} ({r['resolution_switches']}) | {fmt(r['timeouts_pct'])} "
                     f"| {fmt(r['p95_latency_ms'], 0)} | {fmt(r['frames_1280_pct'])} |")
    (docs / f"t4_{trace}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    opt = Path(runs_root) / f"{trace}_optimizer"
    if (opt / "frames.csv").is_file():
        sw = switch_idsw(opt)
        (docs / f"t3_{trace}_idsw.json").write_text(json.dumps(sw, indent=2) + "\n", encoding="utf-8")
        lines = [f"T3 ID switches around each resolution switch ({trace}, optimizer run; "
                 f"{WINDOW} frames before vs after, per stream, summed)", "",
                 "| # | Time (s) | From | To | Streams | Frames before | Frames after | IDSW before | IDSW after |",
                 "|---:|---:|---|---|---:|---:|---:|---:|---:|"]
        skipped = [s for s in sw if not s["streams"]]
        sw_rows = [s for s in sw if s["streams"]]
        for s in sw_rows:
            lines.append(f"| {s['switch']} | {s['t_s']} | {s['from']} | {s['to']} | {s['streams']} | {s['frames_before']} "
                         f"| {s['frames_after']} | {s['idsw_before']} | {s['idsw_after']} |")
        if skipped:
            lines += ["", "Not counted (no frames served after the switch, e.g. after the trace ended): "
                      + ", ".join(f"#{s['switch']} at {s['t_s']} s ({s['from']} -> {s['to']})" for s in skipped)]
        (docs / f"t3_{trace}_idsw.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print()
        print("\n".join(lines))
    plot_runs(present, plots / f"m3_t4_{trace}.png", f"T4 {trace} trace: offered rate, resolution, p95 latency, cores")
    print(f"\nwrote {docs}/t4_{trace}_summary.md and {plots}/m3_t4_{trace}.png")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", default="ramp", choices=["ramp", "bursty", "drift"])
    parser.add_argument("--runs", default=str(RUNS))
    args = parser.parse_args()
    analyze(args.trace, Path(args.runs))


if __name__ == "__main__":
    main()
