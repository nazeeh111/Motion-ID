"""Post-selection diagnostics. None of the perturbed runs can feed back into fitting."""

import argparse
import json
import math
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id import Model, fit
from motion_id.fit import FastRollout
from motion_id.model import transition
from motion_id.records import ARCHIVE_SHA, digest

from .common import BUDGET, MODELS, RESULTS, SEED, TEST, Measure, dump, inventory, load, read


def with_speed(model, r, speed):
    y = np.empty(len(r))
    q = y[0] = float(r.position[0])
    v, prev = float(speed), float(r.command[0])
    for i, u in enumerate(r.command[:-1]):
        q, v = transition(model.params, r.rig, q, v, prev, float(u), bool(r.enabled[i]))
        prev = float(u)
        y[i + 1] = q
    return y


def sensitivity(archive):
    """Compare plausible single perturbations, without estimating their probability."""
    if digest(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("Wrong source archive")
    model = Model.load(MODELS / "md300-hip.json")
    members = {
        row["raw"]: row["member"] for row in read(Path(__file__).with_name("split.json"))
    }
    runs = load(*TEST)
    rows = {}
    initial = []
    with zipfile.ZipFile(archive) as z:
        for r in runs:
            speed = json.loads(z.read(members[r.source_sha256]))["entries"][0]["speed"]
            initial.append(speed)
            base = FastRollout(r)(model.params)
            offset = math.radians(0.5)
            variants = {
                "unchanged": base,
                "first_speed_from_controller": with_speed(model, r, speed),
                "input_one_tick_older": FastRollout(
                    replace(r, command=np.r_[r.command[0], r.command[:-1]])
                )(model.params),
                "gravity_zero_plus_0.5deg": FastRollout(r)(
                    replace(model.params, zero_rad=model.params.zero_rad + offset)
                ),
                "encoder_plus_0.5deg": FastRollout(replace(r, position=r.position + offset))(
                    model.params
                ),
                "payload_plus_5pct": FastRollout(
                    replace(
                        r,
                        rig=replace(
                            r.rig,
                            payload_mass=r.rig.payload_mass * 1.05,
                            payload_inertia=r.rig.payload_inertia * 1.05,
                        ),
                    )
                )(model.params),
                "arm_length_plus_2mm": FastRollout(
                    replace(
                        r,
                        rig=replace(
                            r.rig,
                            arm_length=r.rig.arm_length + (0.002 if r.rig.arm_length else 0),
                        ),
                    )
                )(model.params),
            }
            for key, y in variants.items():
                labels = r.position + (offset if key == "encoder_plus_0.5deg" else 0)
                err = np.abs(y[1:] - labels[1:])
                rows.setdefault(key, []).append(
                    [
                        err.mean(),
                        err[:20].mean(),
                        np.abs(y[1:] - base[1:]).mean(),
                        abs(y[-1] - base[-1]),
                    ]
                )
    names = (
        "mae_rad",
        "initial_100ms_mae_rad",
        "mean_change_in_prediction_rad",
        "endpoint_change_rad",
    )
    stats = {
        key: dict(zip(names, np.mean(values, axis=0).tolist(), strict=True))
        for key, values in rows.items()
    }
    dump(
        RESULTS / "sensitivity.json",
        dict(
            means=stats,
            trajectories=len(runs),
            initial_speed_nonzero=int(np.count_nonzero(initial)),
            max_abs_initial_speed_rad_s=float(np.max(np.abs(initial))),
        ),
    )
    print(stats)


def effort():
    """Nested whole trajectories in an order independent of measured response."""
    all_runs = load("fit")
    order = np.random.default_rng(SEED).permutation(len(all_runs))
    held = load(*TEST)
    evals = [FastRollout(r) for r in held]
    rows = []
    for n in (8, 16, 32, 48):
        rs = [all_runs[i] for i in sorted(order[:n])]
        for variant in ("bam-m3", "motion"):
            if n == 48:
                model = Model.load(MODELS / f"{variant}.json")
                timing = read(RESULTS / f"fit-{variant}.json")
            else:
                with Measure() as t:
                    model = fit(rs, variant=variant, seed=SEED, fast=True, budget=BUDGET)
                timing = t.stats
            errors = [
                np.abs(sim(model.params)[1:] - r.position[1:]).mean()
                for sim, r in zip(evals, held, strict=True)
            ]
            row = dict(
                variant=variant,
                series=inventory(rs),
                passes=BUDGET,
                cpu_s=timing["cpu_s"],
                wall_s=timing["wall_s"],
                test_mae_rad=float(np.mean(errors)),
            )
            rows.append(row)
            print(n, variant, row["test_mae_rad"], flush=True)
    dump(RESULTS / "effort.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    sensitivity(parser.parse_args().archive)
    effort()
