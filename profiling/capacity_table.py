"""T2 capacity table: frames/s per replica and HOTA for each detector variant.

All rows come from the M3 node (make t2). C1 is the re-measured 640 px value.

    python -m profiling.capacity_table
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "docs" / "profile"
T6 = PROFILE / "t6_stage_profile.csv"
LONG_POISSON = PROFILE / "t2_long_poisson.csv"
LONG_REGULAR = PROFILE / "t2_long.csv"
LONG = LONG_POISSON if LONG_POISSON.is_file() else LONG_REGULAR
SLA = ROOT / "docs" / "sla.json"
OUT_JSON = PROFILE / "capacity_table.json"
OUT_MD = PROFILE / "capacity_table.md"
C1_ASSIGNMENT = 8.7
C1_VARIANT = "yolo26n-pt-imgsz640"


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fnum(value):
    return None if value in (None, "", "None") else float(value)


def check_node(row, path):
    where = row.get("measured_on") or ""
    if "k3s" not in where:
        raise SystemExit(f"{path.name}: row for {row.get('variant')} was not measured on the k3s node "
                         f"(measured_on={where!r}); re-run it on the course VM")
    return where


def fmt_rate(value):
    return "-" if value is None else f"{value:.2f}"


def main():
    if not LONG.is_file():
        raise SystemExit(f"{LONG} is missing: run `make t2` on the course VM first")
    sla = json.loads(SLA.read_text(encoding="utf-8"))
    slo_ms = float(sla["slo_p95_ms"])
    target = float(sla["target_rps"])

    long_rows = read(LONG)
    nodes = {check_node(row, LONG) for row in long_rows}
    if len(nodes) != 1:
        raise SystemExit(f"{LONG.name} mixes nodes {sorted(nodes)}; M3 needs one node")
    node = nodes.pop()

    rows = {}
    for row in long_rows:  # later rows win
        cores = int(row["cores_per_replica"])
        rows[(row["variant"], cores)] = {
            "variant": row["variant"], "cores_per_replica": cores, "batch": int(row["batch"]),
            "frames_per_s_per_replica": fnum(row["max_throughput_slo_rps"]) or 0.0,
            "hota": fnum(row["accuracy_hota"]),
            "source": (f"M3 T2, {row.get('arrivals') or 'regular'} arrivals, {fnum(row['probe_seconds']):.0f} s probes"
                       + (f", detector p95 <= {fnum(row['detector_budget_ms']):.0f} ms" if row.get("detector_budget_ms") else "")),
            "measured_on": node,
        }
    if LONG == LONG_POISSON and LONG_REGULAR.is_file():
        for row in read(LONG_REGULAR):
            key = (row["variant"], int(row["cores_per_replica"]))
            if key in rows:
                rows[key]["frames_per_s_regular_arrivals"] = fnum(row["max_throughput_slo_rps"]) or 0.0
    skipped = set()
    best_t6 = {}
    for row in read(T6):
        if row["stage"] != "detect" or row["replicas"] != "1" or row["cores_per_replica"] != "1":
            continue
        if (row["variant"], 1) in rows:
            continue
        if check_node(row, T6) != node:
            skipped.add(row["variant"])
            continue
        rate = fnum(row["max_throughput_slo_rps"]) or 0.0
        if row["variant"] not in best_t6 or rate > best_t6[row["variant"]]["frames_per_s_per_replica"]:
            best_t6[row["variant"]] = {
                "variant": row["variant"], "cores_per_replica": 1, "batch": int(row["batch"]),
                "frames_per_s_per_replica": rate, "hota": fnum(row["accuracy_hota"]),
                "source": "M2 T6 sweep (short probes), best batch", "measured_on": node,
            }
    for variant, row in best_t6.items():
        rows[(variant, 1)] = row
    skipped -= {variant for variant, _ in rows}

    c1_row = rows.get((C1_VARIANT, 1))
    if c1_row and c1_row["frames_per_s_per_replica"] > 0:
        c1 = c1_row["frames_per_s_per_replica"]
        c1_definition = f"640 px, one replica, one core, re-measured on {node} ({c1_row['source']})"
    else:
        c1 = C1_ASSIGNMENT
        c1_definition = "640 px, one replica, one core (assignment value; not re-measured)"

    table = []
    for key in sorted(rows):
        row = rows[key]
        rate = row["frames_per_s_per_replica"]
        row["frames_per_s_per_core"] = rate / row["cores_per_replica"]
        row["relative_to_c1"] = rate / c1
        row["replicas_for_target"] = math.ceil(target / rate) if rate > 0 else None
        row["cores_for_target"] = (None if row["replicas_for_target"] is None
                                   else row["replicas_for_target"] * row["cores_per_replica"])
        table.append(row)

    payload = {
        "measured_on": node,
        "c1_frames_per_s": c1,
        "c1_definition": c1_definition,
        "slo_p95_ms": slo_ms,
        "target_rps": target,
        "variants": table,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"Capacity table (SLO p95 <= {slo_ms:.0f} ms, target {target:.1f} frames/s, C1 = {c1:.2f} frames/s)",
        f"All rows measured on {node}.",
        "",
        "| Variant | Cores / replica | Batch | Frames/s per replica | Frames/s per core | x C1 "
        "| HOTA | Replicas for target | Cores for target | Evenly spaced arrivals (frames/s) | Source |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in table:
        hota = "-" if row["hota"] is None else f"{row['hota']:.1f}"
        reps = "-" if row["replicas_for_target"] is None else str(row["replicas_for_target"])
        cores = "-" if row["cores_for_target"] is None else str(row["cores_for_target"])
        lines.append(
            f"| {row['variant']} | {row['cores_per_replica']} | {row['batch']} "
            f"| {row['frames_per_s_per_replica']:.2f} | {row['frames_per_s_per_core']:.2f} "
            f"| {row['relative_to_c1']:.2f} | {hota} | {reps} | {cores} "
            f"| {fmt_rate(row.get('frames_per_s_regular_arrivals'))} | {row['source']} |")
    if skipped:
        lines += ["", "Not in the table (only measured on another node): " + ", ".join(sorted(skipped))]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
