"""Post-test ST3025 sensitivity checks. Never select parameters from these replays."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id import DT
from motion_id.st3025.fit import Simulations
from motion_id.st3025.plant import HISTORY, lagged, torque, transition

from ..upgrade.study import read, save
from ..upgrade.verify import close
from .acquisitions import Acquisitions
from .plan import PRIMARY
from .study import verify
from .verify import REPORT


def clipping(m, r):
    """Count extra torque clips in a free run, evaluating both laws at the same state."""
    p = m.params
    ref = replace(p, torque_limit_nm=None)
    q, v = float(r.position[0]), 0.0
    goals = (r.command[0],) * HISTORY
    events = 0
    for u, on in zip(r.command[:-1], r.enabled[:-1], strict=True):
        goal = lagged(p.delay_s, goals, float(u))
        request = torque(ref, r.rig, q, v, goal, on)[0]
        events += int(abs(request) > p.torque_limit_nm)
        q, v = transition(p, r.rig, q, v, goal, on)
        goals = (float(u), *goals[:-1])
    return events


def scenarios(model, panel):
    p = model.params
    yield "official", p, panel
    if p.torque_limit_nm is not None:
        yield "remove_extra_limit", replace(p, torque_limit_nm=None), panel
    for sign, name in ((-1, "minus"), (1, "plus")):
        yield name + "_5_ms", replace(p, delay_s=p.delay_s + sign * DT), panel
        yield (
            name + "_2_percent_length",
            p,
            [
                replace(r, rig=replace(r.rig, arm_length=r.rig.arm_length * (1 + sign * 0.02)))
                for r in panel
            ],
        )
        yield (
            name + "_1_encoder_count",
            p,
            [replace(r, position=r.position + sign * 2 * np.pi / 4096) for r in panel],
        )


def run(study, root):
    tests = study.testing(root)
    panel = [r for r in tests if study.index[r.source_sha256]["role"] in PRIMARY]
    groups = {"all": list(range(len(panel)))}
    for group in PRIMARY:
        groups[group] = [
            i for i, r in enumerate(panel) if study.index[r.source_sha256]["role"] == group
        ]
    official = read(root / REPORT / "summary.json")
    results = {}
    for name in ("limited", "bam-m3"):
        model = verify(study, root, name)[0]
        views = {}
        for label, p, runs in scenarios(model, panel):
            sims = Simulations(runs, True)
            if sims.evaluate(p) >= 999:
                raise ValueError("Unstable sensitivity replay")
            stats = {}
            for group, idx in groups.items():
                s = np.mean(sims.metrics[idx], axis=0)
                stats[group] = dict(
                    mae_rad=float(s[0]),
                    abs_drift_rad=float(s[1]),
                    final_second_mae_rad=float(s[2]),
                )
                if label == "official":
                    for k, v in stats[group].items():
                        close(v, official["groups"][group][name][k], k)
            views[label] = stats
        if name == "limited":
            counts = [clipping(model, r) for r in panel]
            activation = {}
            for group, idx in groups.items():
                activation[group] = dict(
                    acquisitions_with_clipping=sum(counts[i] > 0 for i in idx),
                    clipped_ticks=sum(counts[i] for i in idx),
                    total_ticks=sum(len(panel[i]) - 1 for i in idx),
                )
        results[name] = views
    save(
        root / REPORT / "sensitivity.json",
        dict(
            scope="post-test diagnostic only, no refit or interval recalibration",
            unit="rad",
            length_change_fraction=0.02,
            encoder_count_rad=2 * np.pi / 4096,
            delay_change_s=DT,
            extra_torque_limit=activation,
            comparisons=results,
        ),
    )
    print("Clipping events", activation)
    for group in groups:
        print(
            group,
            {k: round(v[group]["mae_rad"] * 1000, 3) for k, v in results["limited"].items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    run(Acquisitions(a.archive), a.root)
