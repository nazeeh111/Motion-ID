"""Pair both the original and retained comparisons on each physical recording."""

import argparse
import csv
import io
from pathlib import Path

from .design import FRESH, TEST, verified_plan
from .examples import write
from .study import read
from .verify import close, verify

METRICS = {
    "endpoint_mrad": ("abs_drift_rad", 1000),
    "signed_endpoint_mrad": ("drift_rad", 1000),
    "last_second_mae_mrad": ("final_second_mae_rad", 1000),
    "mae_mrad": ("mae_rad", 1000),
    "rmse_mrad": ("rmse_rad", 1000),
    "coverage_pct": ("coverage", 100),
    "absolute_coverage_gap_pp": ("abs_coverage_gap", 100),
    "width_mrad": ("width_rad", 1000),
    "interval_score_mrad": ("interval_score_rad", 1000),
    "missed_ticks": ("missed_ticks", 1),
}


def pairs(root, *, validate=True):
    groups = verify(root, full=False) if validate else None
    released = read(root / "results/v02/deployment.json")["outputs"]
    with (root / "results/v02/trajectories.csv").open(newline="") as f:
        source = {(r["method"], r["source"]): r for r in csv.DictReader(f)}
    rows = []
    for entry in verified_plan():
        if entry["role"] not in TEST:
            continue
        axis, key = entry["axis"], entry["source"]
        selected = released[axis]["selected"]
        a, b = source["matched", key], source["profiled", key]
        old, shipped = source["legacy", key], source[selected, key]
        if a["payload_kg"] != b["payload_kg"] or a["n"] != b["n"]:
            raise ValueError("Different traces in a pair")
        row = dict(
            cohort="fresh" if axis in FRESH else "retrospective",
            axis=axis,
            role=entry["role"],
            family=entry["family"],
            kp=entry["kp"],
            cell=entry["cell"],
            inertia_rank=entry["rank"],
            payload_kg=a["payload_kg"],
            ticks=entry["ticks"],
            source=key,
            member=entry["member"],
            selected=selected,
        )
        for label, (field, factor) in METRICS.items():
            convert = int if field == "missed_ticks" else float
            p, q = convert(a[field]) * factor, convert(b[field]) * factor
            row["matched_" + label], row["profiled_" + label] = p, q
            m, n = convert(old[field]) * factor, convert(shipped[field]) * factor
            row["legacy_" + label], row["v02_" + label] = m, n
            delta = "coverage_pp" if label == "coverage_pct" else label
            row["profiled_minus_matched_" + delta] = q - p
            row["v02_minus_legacy_" + delta] = n - m
        rows.append(row)
    if groups is not None:
        cohort = [r for r in rows if r["cohort"] == "fresh" and r["role"] == "sweep"]
        for which, key in (
            ("matched", "matched"),
            ("profiled", "profiled"),
            ("matched", "v02"),
            ("legacy", "legacy"),
        ):
            close(
                sum(r[key + "_endpoint_mrad"] for r in cohort) / len(cohort),
                1000 * groups["fresh-sweep"][which]["abs_drift_rad"],
            )
    return rows


def write_table(root):
    rows = pairs(root)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    out = root / "results/v02/paired-runs.csv"
    write(out, buf.getvalue().encode())
    print("Paired", len(rows), "recordings", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    write_table(p.parse_args().root)
