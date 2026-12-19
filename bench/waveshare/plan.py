"""Allocate ST3025 recordings using headers and clocks only."""

import argparse
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

from motion_id.records import DT, digest

PLAN = Path(__file__).with_name("plan.json")
URL = "https://github.com/i1Cps/duck_mini_pro_headless/releases/download/st3025-bam-data-v1/waveshare_st3025_raw.zip"
SHA = "ae103fe4f05d825005944a860c5de0a0505cd629698b3b54f1f8ff0404120017"
SWEEP = "sin_time_square"
PRIMARY = ("sweep", "family", "gain")
TEST = (*PRIMARY, "passive")
FIT = {(0, 16), (2, 4), (3, 32), (5, 16), (6, 4)}
VALIDATION = {(1, 32), (4, 4), (6, 16)}
CALIBRATION = {(0, 4), (2, 32), (4, 16)}
SIZES = dict(fit=29, validation=9, calibration=13, sweep=16, family=27, gain=14, passive=27)


def assign(rank, kp, family):
    if family == "nothing":
        return "passive"
    if family == "sin_sin":
        return "family"
    if family == SWEEP:
        for name, pairs in (
            ("fit", FIT),
            ("validation", VALIDATION),
            ("calibration", CALIBRATION),
        ):
            if (rank, kp) in pairs:
                return name
        return "sweep"
    if kp == 8:
        return "gain"
    shift = {"lift_and_drop": 0, "up_and_down": 7}[family]
    idx = (rank * 3 + (4, 16, 32).index(kp) + shift) % 20
    if idx in (0, 5, 10, 15, 18):
        return "calibration"
    return "validation" if idx in (1, 11, 16) else "fit"


def check(rows):
    if len(rows) != 135 or len({r["source"] for r in rows}) != 135:
        raise ValueError("Incomplete or repeated recording")
    if Counter(x["role"] for x in rows) != SIZES:
        raise ValueError("Unexpected group sizes")
    if len({(x["rank"], x["kp"], x["family"]) for x in rows}) != 135:
        raise ValueError("Repeated acquisition setting")
    for row in rows:
        if (
            row["role"] != assign(row["rank"], row["kp"], row["family"])
            or row["kp"] == 8
            and row["role"] not in TEST
            or row["family"] in ("sin_sin", "nothing")
            and row["role"] not in TEST
        ):
            raise ValueError("Partition changed")
    return rows


def build(path):
    if digest(path.read_bytes()) != SHA:
        raise ValueError("Wrong ST3025 archive")
    rows = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".json"):
                continue
            raw = z.read(name)
            d = json.loads(raw)
            t = [float(a["timestamp"]) for a in d.pop("entries")]
            gaps = [b - a for a, b in zip(t, t[1:], strict=False)]
            if d["motor"] != "waveshare_st3025" or not 0 < min(gaps) <= max(gaps) < 0.010:
                raise ValueError("Unknown sensor or clock")
            j = (d["mass"] + d["arm_mass"] / 3) * d["length"] ** 2
            rows.append(
                dict(
                    source=digest(raw),
                    member=name,
                    family=d["trajectory"],
                    kp=d["kp"],
                    inertia_kg_m2=j,
                    voltage_v=d["vin"],
                    samples=len(t),
                    ticks=math.floor((t[-1] - t[0]) / DT + 1e-10),
                )
            )
    levels = sorted(set(x["inertia_kg_m2"] for x in rows))
    if len(levels) != 7:
        raise ValueError("Expected seven physical loads")
    for row in rows:
        row["rank"] = levels.index(row["inertia_kg_m2"])
        row["role"] = assign(row["rank"], row["kp"], row["family"])
    return check(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    rows = build(a.archive)
    buf = "[\n" + ",\n".join(json.dumps(x, sort_keys=True) for x in rows) + "\n]\n"
    if a.out:
        with a.out.open("x") as f:
            f.write(buf)
    elif PLAN.read_bytes() != buf.encode():
        raise ValueError("Local plan differs")
    print(digest(buf.encode()), Counter(x["role"] for x in rows))
