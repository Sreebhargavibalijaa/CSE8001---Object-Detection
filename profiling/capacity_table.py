"""Capacity table: frames/s per replica and HOTA for each detector variant.

C1 is 8.7 frames/s (640 px, one replica, one core). Rates are the best
1-replica, 1-core T6 point that still meets the SLO. A variant whose p95
stays above the SLO even at low load has 0 frames/s.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T6 = ROOT / "docs" / "profile" / "t6_stage_profile.csv"
OUT = ROOT / "docs" / "profile" / "capacity_table.json"
C1 = 8.7


def main():
    rows = list(csv.DictReader(T6.open(encoding="utf-8")))
    detect = [row for row in rows if row["stage"] == "detect"
              and row["replicas"] == "1" and row["cores_per_replica"] == "1"]
    by_variant = {}
    for row in detect:
        rate = float(row["max_throughput_slo_rps"] or 0)
        current = by_variant.get(row["variant"])
        if current is None or rate > current["frames_per_s_per_replica"]:
            by_variant[row["variant"]] = {
                "variant": row["variant"],
                "frames_per_s_per_replica": rate,
                "batch": int(row["batch"]),
                "hota": float(row["accuracy_hota"]),
                "cores": 1,
                "replicas": 1,
                "source": "t6 course VM, best batch at 1 replica x 1 core",
            }
    table = []
    for variant in sorted(by_variant):
        row = by_variant[variant]
        row["relative_to_c1"] = row["frames_per_s_per_replica"] / C1
        table.append(row)
    payload = {
        "c1_frames_per_s": C1,
        "c1_definition": "640 px, one replica, one core. Assignment value 8.7; VM T0 was 8.73.",
        "slo_p95_ms": 324.14,
        "variants": table,
    }
    long_path = ROOT / "docs" / "profile" / "t6_1280_long.json"
    if long_path.is_file():
        payload["yolo1280_long_runs"] = json.loads(long_path.read_text(encoding="utf-8"))
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"C1 = {C1} frames/s")
    print(f"{'variant':<32} {'frames/s':>10} {'HOTA':>8} {'vs C1':>8}")
    for row in table:
        print(f"{row['variant']:<32} {row['frames_per_s_per_replica']:10.2f} "
              f"{row['hota']:8.1f} {row['relative_to_c1']:8.2f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
