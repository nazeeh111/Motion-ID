"""Reconstruct the validation choice from all individual errors and timing blocks."""

import argparse
import math
import statistics
from pathlib import Path

import numpy as np

from motion_id.records import digest
from motion_id.st3025 import replay
from motion_id.st3025.native import Native

from ..upgrade.study import read, save, threads
from .plan import SWEEP
from .select import DECISION, check_choice, eligibility
from .study import METHODS, PLAN_SHA, Study, inventory, verify

CHECK = "results/st3025/development-check.json"


def modes(runs, predictions, widths):
    """Condition equal-trajectory mass on the actual drive bit for the transition."""
    out = {}
    for label in ("all", "powered", "disabled"):
        count = hits = 0
        mass = covered = 0.0
        contributors = 0
        for r, p, w in zip(runs, predictions, widths, strict=True):
            on = r.enabled[:-1]
            mask = np.ones_like(on) if label == "all" else on == (label == "powered")
            ok = np.abs(p[1:] - r.position[1:]) <= w[1:]
            n = int(mask.sum())
            c = int((ok & mask).sum())
            contributors += int(n > 0)
            count += n
            hits += c
            mass += n / len(ok)
            covered += c / len(ok)
        out[label] = dict(
            runs=contributors,
            ticks=count,
            hits=hits,
            mass=mass / len(runs),
            coverage=covered / mass if mass else None,
        )
    return out


def direct(r, y, w):
    """Exclude the first pose. Endpoints contribute magnitudes before averaging."""
    if len(y) != len(r) or len(w) != len(r) or y[0] != r.position[0]:
        raise ValueError("Invalid rollout")
    err = [abs(float(p) - float(q)) for p, q in zip(y[1:], r.position[1:], strict=True)]
    widths = list(map(float, w[1:]))
    return dict(
        abs_drift_rad=err[-1],
        final_second_mae_rad=statistics.fmean(err[-200:]),
        mae_rad=statistics.fmean(err),
        coverage=sum(e <= a for e, a in zip(err, widths, strict=True)) / len(err),
        width_rad=2 * statistics.fmean(widths),
        interval_score_rad=statistics.fmean(
            2 * a + 20 * max(e - a, 0) for e, a in zip(err, widths, strict=True)
        ),
    )


def average(values):
    out = {k: statistics.fmean(v[k] for v in values) for k in values[0]}
    return dict(out, runs=len(values), gap=abs(out["coverage"] - 0.90))


def online(model, r, y, w):
    env = Native(model, r.rig)
    env.reset(r.position[0], r.command[0])
    dq, dw = 0.0, abs(env.radius - w[0])
    for j, (u, bit) in enumerate(zip(r.command[:-1], r.enabled[:-1], strict=True), start=1):
        q = env.step(u, bool(bit))
        dq = max(dq, abs(q - y[j]))
        dw = max(dw, abs(env.radius - w[j]))
    if not max(dq, dw) < 1e-9:
        raise ValueError("Scoring and online execution disagree")
    return float(dq), float(dw)


def reconstruct(study, root):
    threads()
    decision = read(root / DECISION)
    eligible, inputs = eligibility(study, root)
    runs = study.development("validation")
    if (
        decision["files"] != inputs
        or decision["plan_sha256"] != PLAN_SHA
        or decision["validation"] != inventory(runs)
        or decision["validation_ids"] != [r.source_sha256 for r in runs]
        or len(runs) != 9
        or sum(r.family == SWEEP for r in runs) != 3
    ):
        raise ValueError("Unexpected validation panel")
    checked = check_choice(decision, eligible)
    cost = read(root / "results/st3025/training.json")
    ratios = [
        b["measurements"]["limited"]["cpu_s"] / b["measurements"]["bam-m3"]["cpu_s"]
        for b in cost["blocks"]
    ]
    med = statistics.median(ratios)
    epochs = read(root / "results/st3025/fit-learned.json")["passes"]
    if len(ratios) != 24 or (med <= 1.05) != eligible or epochs != 160:
        raise ValueError("Unexpected training budget")
    cal = study.development("calibration")
    stats = {"all": {}, "sweep": {}}
    comparisons, coverage = {}, {}
    for name in METHODS:
        model, _ = verify(study, root, name)
        coverage[name] = {}
        for role, panel in (("calibration", cal), ("validation", runs)):
            ys = [replay(model, r) for r in panel]
            widths = [model.radii(r, y) for r, y in zip(panel, ys, strict=True)]
            coverage[name][role] = modes(panel, ys, widths)
        diffs = [online(model, r, y, w) for r, y, w in zip(runs, ys, widths, strict=True)]
        comparisons[name] = dict(
            q_rad=max(p[0] for p in diffs), radius_rad=max(p[1] for p in diffs)
        )
        values = [direct(r, y, w) for r, y, w in zip(runs, ys, widths, strict=True)]
        for group in stats:
            s = average(
                [
                    v
                    for r, v in zip(runs, values, strict=True)
                    if group == "all" or r.family == SWEEP
                ]
            )
            stats[group][name] = s
            for key, value in s.items():
                if not math.isclose(
                    value, decision["groups"][group][name][key], rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"Discrepancy in {group} / {name} / {key}")
    a, b = stats["all"]["limited"], stats["all"]["bam-m3"]
    x, y = stats["sweep"]["limited"], stats["sweep"]["bam-m3"]
    gates = dict(
        sweep_endpoint=x["abs_drift_rad"] < y["abs_drift_rad"],
        coverage_gap=abs(a["coverage"] - 0.90) < abs(b["coverage"] - 0.90),
        interval_score=a["interval_score_rad"] < b["interval_score_rad"],
        all_mae=a["mae_rad"] / b["mae_rad"] <= 1.05,
        sweep_tail=x["final_second_mae_rad"] / y["final_second_mae_rad"] <= 1.05,
        training_cost=med <= 1.05,
    )
    if gates != decision["qualification"] or checked != (
        "limited" if all(gates.values()) else "bam-m3"
    ):
        raise ValueError("Independent decision differs")
    return dict(
        decision_sha256=digest((root / DECISION).read_bytes()),
        validation_choice=checked,
        qualification=gates,
        groups=stats,
        modes=coverage,
        max_online_difference=comparisons,
        validation_rollouts=len(runs) * len(METHODS),
        validation_ticks_per_arm=sum(len(r) - 1 for r in runs),
        paired_median_cpu_ratio=med,
        blocks_over_margin=sum(x > 1.05 for x in ratios),
        history_model=dict(
            optimizer_epochs=epochs,
            fit_scoring=1,
            total_fit_passes=epochs + 1,
            calibration_passes=1,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = reconstruct(Study(args.archive), args.root)
    save(args.root / CHECK, report)
    print("Verified", report["validation_choice"], report["max_online_difference"])
