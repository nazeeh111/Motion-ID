"""Pair every retained ST3025 estimate with its experimental alternative."""

import argparse
import csv
import io
from pathlib import Path

from ..upgrade.examples import write
from ..upgrade.study import read
from .plan import PLAN, TEST
from .study import ROOT
from .verify import REPORT, records

FIELDS = dict(
    endpoint="abs_drift_rad",
    tail="final_second_mae_rad",
    mae="mae_rad",
    coverage="coverage",
    width="width_rad",
    interval_score="interval_score_rad",
)


def paired(root):
    rows = [r for r in read(PLAN) if r["role"] in TEST]
    table = records(root, rows, read(root / REPORT / "summary.json"))
    pairs = []
    for i, row in enumerate(rows):
        item = {
            k: row[k]
            for k in ("source", "member", "role", "rank", "kp", "family", "voltage_v", "ticks")
        }
        for name, k in FIELDS.items():
            scale = 100 if name == "coverage" else 1000
            a, b = table["bam-m3"][i][k] * scale, table["limited"][i][k] * scale
            unit = "percent" if name == "coverage" else "mrad"
            item[f"m3_{name}_{unit}"] = a
            item[f"limited_{name}_{unit}"] = b
            suffix = "pp" if name == "coverage" else unit
            item[f"limited_minus_m3_{name}_{suffix}"] = b - a
        pairs.append(item)
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(pairs[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(pairs)
    return f.getvalue().encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ROOT)
    args = p.parse_args()
    write(args.root / REPORT / "paired-runs.csv", paired(args.root))
