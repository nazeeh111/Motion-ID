"""Account for clocks, geometry and sensor sensitivity without fitting to tests."""

import argparse
import json
import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id import DT, import_md300
from motion_id.fit import FastRollout
from motion_id.model import transition
from motion_id.records import ARCHIVE_SHA, G

from .design import AXES, FRESH, TEST
from .evaluate import review_frozen
from .study import PLAN_SHA, Study, save


def describe(x):
    keys = ("min", "median", "p99", "max")
    return dict(zip(keys, np.quantile(x, (0, 0.5, 0.99, 1)).tolist(), strict=True))


def inspect(z, rows):
    periods, offsets, ages, tails, speed, inertia, gravity = [], [], [], [], [], [], []
    sizes = Counter()
    grids = Counter()
    modules = Counter()
    zero = defaultdict(set)
    cells = {}
    unmapped = []
    skipped_commands = 0
    skipped_edges = 0
    for row in rows:
        raw = z.read(row["member"])
        d = json.loads(raw)
        r = import_md300(raw)
        if r.source_sha256 != row["source"] or len(r) - 1 != row["ticks"]:
            raise ValueError("Source or grid mismatch")
        e = d["entries"]
        t = np.array([x["timestamp"] for x in e])
        periods.extend(np.diff(t))
        speed.append(abs(e[0]["speed"]))
        offsets.append(t[0])
        t -= t[0]
        grid = np.arange(len(r)) * DT
        idx = np.searchsorted(t, grid + 5e-13, side="right") - 1
        ages.extend(grid - t[idx])
        tails.append(t[-1] - r.duration)
        u = np.array([x["goal_position"] for x in e])
        on = np.array([x["torque_enable"] for x in e])
        np.testing.assert_array_equal(r.command, u[idx])
        np.testing.assert_array_equal(r.enabled, on[idx])
        np.testing.assert_array_equal(
            r.position, np.interp(grid, t, [x["position"] for x in e])
        )
        # Distinguish unused raw frames from a missed *change* of value.
        unused = np.ones(len(t), dtype=bool)
        unused[idx] = False
        skipped_commands += int(np.sum(unused[1:] & (np.diff(u) != 0)))
        skipped_edges += int(np.sum(unused[1:] & (np.diff(on) != 0)))
        sizes[row["role"]] += len(t)
        grids[row["role"]] += len(grid) - 1
        modules[r.module] += 1
        zero[r.module].add(d["zero_dd"])
        rig = r.rig.payload()
        rig.pop("kp")
        geom = dict(
            rank=row["rank"],
            module=r.module,
            geometry=rig,
            inertia_kg_m2=r.rig.inertia,
            gravity_nm=r.rig.gravity,
        )
        if cells.setdefault(row["cell"], geom) != geom:
            raise ValueError("Inconsistent load geometry")
        proc = row["member"].replace("/raw/", "/processed/")
        if proc not in z.namelist():
            unmapped.append(row["source"])
        elif r.rig.inertia:
            p = json.loads(z.read(proc))
            j = (p["mass"] + p["arm_mass"] / 3) * p["length"] ** 2
            g = (p["mass"] + p["arm_mass"] / 2) * p["length"] * G
            inertia.append(abs(j - r.rig.inertia))
            gravity.append(abs(g - r.rig.gravity))
    if min(ages) < -5e-13 or max(tails) >= DT or min(tails) < -5e-13:
        raise ValueError("Grid outside recording")
    return dict(
        recordings=len(rows),
        raw_frames=sum(sizes.values()),
        raw_by_role=sizes,
        grid_intervals=sum(grids.values()),
        ticks_by_role=grids,
        module_counts=modules,
        firmware_zero_dd={k: sorted(v) for k, v in zero.items()},
        loads=cells,
        spacing_s=describe(periods),
        first_stamp_s=describe(offsets),
        first_abs_speed_rad_s=describe(speed),
        input_age_s=describe(ages),
        dropped_tail_s=describe(tails),
        raw_duration_s=float(sum(periods)),
        unused_raw_goal_changes=skipped_commands,
        unused_raw_enable_changes=skipped_edges,
        matched_nonempty_geometry=len(inertia),
        missing_processed=unmapped,
        max_inertia_difference_kg_m2=max(inertia, default=None),
        max_gravity_difference_nm=max(gravity, default=None),
    )


def alternative_start(m, r, initial_speed):
    y = np.empty(len(r))
    q = y[0] = float(r.position[0])
    last, v = r.command[0], initial_speed
    for i, u in enumerate(r.command[:-1]):
        q, v = transition(m.params, r.rig, q, v, last, u, bool(r.enabled[i]), m.response)
        last, y[i + 1] = u, q
    return y


def sensitivity(m, r, speed):
    """Deliberate one-factor perturbations. None changes the published parameters."""

    def run(recording):
        return FastRollout(recording)(m.params, m.response)

    rig = r.rig
    offset = math.radians(0.5)
    base = run(r)
    predictions = {
        "unchanged": base,
        "same_fit_without_speed_curve": FastRollout(r)(m.params),
        "first_controller_speed": alternative_start(m, r, speed),
        "goal_5ms_older": run(replace(r, command=np.r_[r.command[0], r.command[:-1]])),
        "encoder_plus_half_deg": run(replace(r, position=r.position + offset)) - offset,
        "encoder_minus_half_deg": run(replace(r, position=r.position - offset)) + offset,
        "arm_plus_2mm": run(
            replace(
                r,
                rig=replace(rig, arm_length=rig.arm_length + (0.002 if rig.arm_length else 0)),
            )
        ),
    }
    for factor, name in ((0.95, "payload_minus_5pct"), (1.05, "payload_plus_5pct")):
        loaded = replace(
            rig,
            payload_mass=rig.payload_mass * factor,
            payload_inertia=rig.payload_inertia * factor,
        )
        predictions[name] = run(replace(r, rig=loaded))
    for key, y in predictions.items():
        e = np.abs(y[1:] - r.position[1:])
        yield (
            key,
            (
                e.mean(),
                e[-1],
                e[-200:].mean(),
                abs(y[-1] - base[-1]),
                np.mean(np.abs(y[1:] - base[1:])),
            ),
        )


def run(study, root):
    subjects = review_frozen(study, root)
    clocks = {}
    analysis = defaultdict(lambda: defaultdict(list))
    with zipfile.ZipFile(study.archive) as z:
        for axis in AXES:
            rows = [r for r in study.rows if r["axis"] == axis]
            clocks[axis] = inspect(z, rows)
            models, decision = subjects[axis]
            chosen = models[decision["selected"]]
            for r in study.held_out(axis):
                row = study.index[r.source_sha256]
                speed = json.loads(z.read(row["member"]))["entries"][0]["speed"]
                for key, metrics in sensitivity(chosen, r, speed):
                    for group in (axis, "fresh") if axis in FRESH else (axis,):
                        analysis[group][key].append(metrics)
                        analysis[group + "-" + row["role"]][key].append(metrics)
            print(axis, "audited", len(rows), "recordings", flush=True)
    stats = {}
    fields = (
        "mae_rad",
        "abs_drift_rad",
        "final_second_mae_rad",
        "abs_endpoint_change_rad",
        "mean_abs_change_rad",
    )
    for group, conditions in analysis.items():
        stats[group] = {
            key: dict(
                runs=len(x), **dict(zip(fields, np.mean(x, axis=0).tolist(), strict=True))
            )
            for key, x in conditions.items()
        }
    if stats["fresh"]["unchanged"]["runs"] != sum(
        r["axis"] in FRESH and r["role"] in TEST for r in study.rows
    ):
        raise ValueError("Wrong sensitivity population")
    save(
        root / "results/v02/audit.json",
        dict(
            plan_sha256=PLAN_SHA,
            archive_sha256=ARCHIVE_SHA,
            measurements=clocks,
            sensitivity=stats,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    run(Study(a.archive), a.destination)
