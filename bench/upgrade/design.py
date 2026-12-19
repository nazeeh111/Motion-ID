"""Define the blind split from acquisition settings, filenames and clocks only."""

import argparse
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

from motion_id.records import ARCHIVE_SHA, DT, digest

PLAN = Path(__file__).with_name("plan.json")
AXES = ("side", "hip", "knee")
FRESH = ("side", "knee")
FAMILY = dict(zip(AXES, ("abd_sweep", "gait_hip", "gait_knee"), strict=True))
CHIRP = "sin_time_square"
SLOW = ("lift_and_drop", "sin_sin", "up_and_down")
TEST = ("sweep", "family", "gain")
REPLACE = {
    "fit": {(0, 40), (4, 160), (5, 40), (6, 80)},
    "validation": {(0, 160), (1, 80), (2, 40)},
}
# Zero-based ranks by added inertia. All these cells exist on all three outputs.
PROBES = {
    "fit": {(2, 80), (5, 80), (6, 80), (7, 80)},
    "validation": {(4, 40), (6, 40), (5, 160)},
}


def legacy_role(rank, family, kp):
    if family not in SLOW:
        return "sweep" if family == CHIRP else "family"
    if kp == 120:
        return "gain"
    bucket = (rank + 3 * SLOW.index(family) + (40, 80, 160).index(kp)) % 8
    return "validation" if bucket == 0 else "calibration" if bucket < 3 else "fit"


def assign(cell, inertia_rank, family, kp):
    original = legacy_role(cell, family, kp)
    if family == CHIRP:
        for part, probes in PROBES.items():
            if (inertia_rank, kp) in probes:
                return part, original
    if family == "up_and_down" and (cell, kp) in REPLACE.get(original, set()):
        return "legacy-only", original
    return original, original


def metadata(z, axis):
    number = 1 + AXES.index(axis)
    folder = f"md300_logs/id_{number}/raw/"
    for name in sorted(z.namelist()):
        if not (name.startswith(folder) and name.endswith(".json")):
            continue
        raw = z.read(name)
        h = json.loads(raw)
        stamps = [row["timestamp"] for row in h.pop("entries")]
        gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
        if not 0 < min(gaps) <= max(gaps) <= 2 * DT + 1e-12:
            raise ValueError(f"Clock gap in {name}")
        if (
            (h["servo_id"] - 1) % 3 + 1 != number
            or h["trajectory"] not in (*SLOW, CHIRP, FAMILY[axis])
            or h["kp"] not in (40, 80, 120, 160)
        ):
            raise ValueError(f"Unknown protocol cell in {name}")
        length = h["geometry_arm_length"]
        payload = h["geometry_payload_mass"]
        inertia = (
            payload * (length + h["geometry_payload_offset"]) ** 2
            + h["geometry_arm_mass"] * length**2 / 3
            + h["geometry_payload_inertia"]
        )
        yield dict(
            cell=(str(h["module"]), length, payload),
            inertia=inertia,
            family=h["trajectory"],
            kp=int(h["kp"]),
            ticks=math.floor((stamps[-1] - stamps[0]) / DT + 1e-10),
            source=digest(raw),
            member=name,
            axis=axis,
        )


def design(archive):
    if digest(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("Wrong public archive")
    assignment = []
    with zipfile.ZipFile(archive) as z:
        for axis in AXES:
            rows = list(metadata(z, axis))
            cells = sorted({r["cell"] for r in rows})
            ordered = sorted({(r["inertia"], r["cell"]) for r in rows})
            if len(cells) != 8 or len(ordered) != 8:
                raise ValueError("Unexpected rig")
            for row in rows:
                cell = row["cell"]
                row["rank"] = ordered.index((row.pop("inertia"), cell))
                row["cell"] = cells.index(cell)
                row["role"], row["legacy"] = assign(
                    row["cell"], row["rank"], row["family"], row["kp"]
                )
                assignment.append(row)
    check(assignment)
    return assignment


def check(rows):
    if len(rows) != 489 or len({r["source"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated raw recording")
    if len({r["member"] for r in rows}) != len(rows):
        raise ValueError("Repeated archive member")
    for axis in AXES:
        group = [r for r in rows if r["axis"] == axis]
        counts = Counter(r["role"] for r in group)
        legacy = Counter(r["legacy"] for r in group)
        for role, ceiling in (("fit", 48), ("calibration", 19), ("validation", 9)):
            if not 0 < counts[role] == legacy[role] <= ceiling:
                raise ValueError(f"Unequal budgets for {axis}/{role}")

        def development_ticks(field, group=group):
            return sum(
                r["ticks"] for r in group if r[field] in {"fit", "calibration", "validation"}
            )

        if development_ticks("role") != development_ticks("legacy"):
            raise ValueError("Acquisition durations differ")
        by_cell = {}
        for row in group:
            f, cell, kp = row["family"], row["cell"], row["kp"]
            if row["role"] != by_cell.setdefault((f, cell, kp), row["role"]):
                raise ValueError("Repeated condition crossed a split")
            if row["role"] in TEST and row["legacy"] not in TEST:
                raise ValueError("Test entry used for development")
            if (f == FAMILY[axis] or kp == 120) and row["role"] not in TEST:
                raise ValueError("Held-out condition in development")
        if (
            counts["legacy-only"] != 7
            or sum(counts[k] for k in TEST) != {"side": 84, "hip": 85, "knee": 85}[axis]
        ):
            raise ValueError(f"Wrong test size for {axis}")


def verified_plan():
    rows = json.loads(PLAN.read_bytes())
    check(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    table = design(a.archive)
    if a.out:
        with a.out.open("x") as f:
            f.write("[\n" + ",\n".join(json.dumps(r, sort_keys=True) for r in table) + "\n]\n")
    elif table != verified_plan():
        raise ValueError("Regenerated split differs from the release")
    for name in AXES:
        subset = [r for r in table if r["axis"] == name]
        for design_name in ("role", "legacy"):
            print(
                name,
                design_name,
                {
                    k: (
                        sum(r[design_name] == k for r in subset),
                        round(DT * sum(r["ticks"] for r in subset if r[design_name] == k), 4),
                    )
                    for k in sorted({r[design_name] for r in subset})
                },
            )
