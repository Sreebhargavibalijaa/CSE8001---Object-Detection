"""T1 and T2 figures from the saved results.

    docs/plots/m3_t1_reconfig.png
    docs/plots/m3_t2_profiles.png
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "docs" / "profile"
PLOTS = ROOT / "docs" / "plots"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def t1_figure(src=PROFILE / "reconfig.json", out=PLOTS / "m3_t1_reconfig.png"):
    if not Path(src).is_file():
        return None
    plt = _plt()
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    events = [e for e in data["timeline"]["events"] if e.get("rep") == 1]
    later = [e["t_s"] for e in data["timeline"]["events"] if (e.get("rep") or 0) > 1]
    t_from = events[0]["t_s"] - 5 if events else 0
    t_to = min([events[-1]["t_s"] + 5 if events else float("inf")] + later[:1])
    samples = [s for s in data["timeline"]["samples"] if t_from <= s["t_s"] <= t_to]
    first, last = (samples[0]["counts"], samples[-1]["counts"]) if samples else ({}, {})
    pods = sorted(p for p in last if last[p] - first.get(p, 0) > 0)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.7, 1]})
    for pod in pods:
        base = next((s["counts"].get(pod, 0) for s in samples), 0)
        ax.plot([s["t_s"] for s in samples], [s["counts"].get(pod, 0) - base for s in samples],
                lw=1.4, label=f"{'-'.join(pod.split('-')[:2])}-…-{pod.split('-')[-1]}")
    level, last_t = 0, None
    for e in events:
        ax.axvline(e["t_s"], color="0.5", ls=":", lw=0.9)
        # alternate label heights so close events do not overlap
        level = (level + 1) % 2 if last_t is not None and e["t_s"] - last_t < 4.0 else 0
        last_t = e["t_s"]
        ax.text(e["t_s"], 0.02 + 0.5 * level, " " + e["event"], rotation=90, va="bottom", fontsize=7,
                color="0.3", transform=ax.get_xaxis_transform())
    ax.set_xlabel("time since start of run (s)")
    ax.set_ylabel("frames served (cumulative)")
    ax.set_title("T1: frames per detector pod, repeat 1")
    ax.legend(fontsize=6.5, loc="upper left")
    s = data["summary"]
    groups = [("scale-out\n640 1→3", [v for r in data["repeats"] for v in r["scale_out"]["first_frame_s"].values()]),
              ("switch\n640→1280", [r["switch_640_to_1280"]["first_frame_s"] for r in data["repeats"]]),
              ("switch\n1280→640", [r["switch_1280_to_640"]["first_frame_s"] for r in data["repeats"]])]
    bx.boxplot([g[1] for g in groups], tick_labels=[g[0] for g in groups], widths=0.5)
    for i, (_, values) in enumerate(groups, 1):
        bx.scatter([i] * len(values), values, s=14, color="tab:blue", zorder=3)
    bx.set_ylabel("scale call -> first frame on new pod (s)")
    bx.set_ylim(bottom=0)
    bx.set_title(f"T1.4 reconfiguration time ({len(data['repeats'])} repeats)\n"
                 f"longest gap between frames: {s['longest_gap_during_switch_ms']:.0f} ms", fontsize=9)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def t2_figure(src=PROFILE / "t2_long.json", out=PLOTS / "m3_t2_profiles.png", title_note="evenly spaced arrivals"):
    if not Path(src).is_file():
        return None
    plt = _plt()
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    runs = data["runs"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    colors = iter(["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:gray"])
    for key in sorted(runs):
        color = next(colors)
        probes = [p for p in runs[key]["probes"] if p.get("p95_ms") is not None and p.get("target_rps")]
        summary = runs[key]["summary"]
        x = [p["target_rps"] for p in probes]
        y = [p["p95_ms"] for p in probes]
        ok = [bool(p.get("meets_slo")) for p in probes]
        ax.scatter([a for a, k in zip(x, ok) if k], [b for b, k in zip(y, ok) if k], color=color, s=28)
        ax.scatter([a for a, k in zip(x, ok) if not k], [b for b, k in zip(y, ok) if not k], s=28,
                   facecolors="none", edgecolors=color)
        best = summary.get("max_throughput_slo_rps")
        label = (f"{summary['variant'].replace('yolo26n-', '')} @ {summary['cores_per_replica']} core(s): "
                 f"max {float(best or 0):.2f} fps ({float(summary['probe_seconds']):.0f} s probes)")
        ax.axvline(float(best or 0), color=color, ls="--", lw=0.9, label=label)
    ax.axhline(data["slo_p95_ms"], color="k", ls=":", lw=1,
               label=(f"detector budget {data['slo_p95_ms']:.0f} ms (SLO {data['end_to_end_slo_ms']:.0f} ms "
                      f"minus {data['tracker_allowance_ms']:.0f} ms for the tracker)"
                      if data.get("tracker_allowance_ms") else f"SLO {data['slo_p95_ms']:.0f} ms"))
    ax.set_yscale("log")
    ax.set_xlabel("offered frames/s (one replica)")
    ax.set_ylabel("p95 latency (ms)")
    ax.set_title(f"T2: one detector replica, every probe (filled = within SLO; {title_note})", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def all_figures():
    return [p for p in (t1_figure(), t2_figure(),
                        t2_figure(PROFILE / "t2_long_poisson.json", PLOTS / "m3_t2_profiles_poisson.png",
                                  "Poisson arrivals")) if p]


if __name__ == "__main__":
    for path in all_figures():
        print(f"wrote {path}")
