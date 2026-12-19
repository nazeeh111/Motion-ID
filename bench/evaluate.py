"""Validation, uncertainty calibration and held-out evaluation are separate stages."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id import Model, replay, score
from motion_id.fit import interval, provenance
from motion_id.records import ARCHIVE_SHA, ARCHIVE_URL, digest

from . import bam_reference
from .common import MODELS, RESULTS, TEST, check_fit, dump, inventory, load, read
from .mujoco_id import NOMINAL, PositionServo

FAIR = ("nominal", "sysid", "bam-m3", "learned", "motion")
PRIORS = ("published-m3", "published-m6")


def predict(method, runs):
    if method == "bam-m3":
        return bam_reference.predict(runs, refit=Model.load(MODELS / "bam-m3.json"))
    if method in PRIORS:
        return bam_reference.predict(runs, prior=method.split("-")[1])
    if method == "motion":
        m = Model.load(MODELS / "motion.json")
        return [replay(m, r) for r in runs]
    if method == "learned":
        import torch

        from .learned import predict as forward
        from .learned import restore

        torch.set_num_threads(1)
        model = restore(read(MODELS / "learned.json"))
        return [forward(model, r) for r in runs]
    if method in ("sysid", "nominal"):
        params = NOMINAL if method == "nominal" else read(MODELS / "sysid.json")["params"]
        result = []
        for r in runs:
            sim = PositionServo(r)
            try:
                result.append(sim.run(params))
            finally:
                sim.close()
        return result
    raise ValueError(method)


def mean(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


def fingerprints():
    return {
        name: digest((MODELS / f"{name}.json").read_bytes())
        for name in FAIR
        if name != "nominal"
    }


def select():
    """Select on validation and reject any out-of-budget or mismatched fit."""
    runs = load("validation")
    fit = load("fit")
    checked = {k: check_fit(k, fit) for k in FAIR if k != "nominal"}
    stats = {}
    for name in FAIR:
        predictions = predict(name, runs)
        rows = [score(r, y) for r, y in zip(runs, predictions, strict=True)]
        stats[name] = mean(rows)
        print(name, stats[name]["mae_rad"], flush=True)
    if checked != fingerprints():
        raise ValueError("Model changed during validation")
    winner = min(stats, key=lambda name: stats[name]["mae_rad"])
    doc = dict(
        selected=winner,
        metric="mean trajectory MAE on validation",
        scores=stats,
        validation=inventory(runs),
        inputs=checked,
    )
    dump(RESULTS / "selection.json", doc)
    print("Selected", winner, flush=True)


def summarize(records, estimates):
    """Trajectory macro means and paired changes under resampling of rig cells."""
    manifest = read(Path(__file__).with_name("split.json"))
    index = {r["raw"]: r for r in manifest}
    groups = {}
    for group in ("all", *TEST, "unseen-families"):
        idx = [
            i
            for i, r in enumerate(records)
            if group == "all"
            or index[r.source_sha256]["role"] == group
            or (group == "unseen-families" and r.family in TEST[1:])
        ]
        metrics = {name: mean([scores[i] for i in idx]) for name, scores in estimates.items()}
        for name, rows in estimates.items():
            errors = [rows[i]["mae_rad"] for i in idx]
            metrics[name].update(
                median_mae_rad=float(np.median(errors)), worst_mae_rad=float(np.max(errors))
            )
        groups[group] = dict(runs=len(idx), stats=metrics)

    selected = read(RESULTS / "selection.json")["selected"]
    paired = {}
    rng = np.random.default_rng(42)
    ids = np.array([index[r.source_sha256]["rig"] for r in records])
    rig_indices = [np.flatnonzero(ids == i) for i in range(8)]
    counts = np.array([len(ii) for ii in rig_indices])
    draw = rng.integers(0, 8, size=(5000, 8))
    for name in FAIR:
        diff = np.array(
            [
                s["mae_rad"] - b["mae_rad"]
                for s, b in zip(estimates[selected], estimates[name], strict=True)
            ]
        )
        sums = np.array([diff[ii].sum() for ii in rig_indices])
        samples = sums[draw].sum(1) / counts[draw].sum(1)
        paired[name] = dict(
            mean_difference_rad=float(diff.mean()),
            wins=int((diff < 0).sum()),
            ties=int((diff == 0).sum()),
            losses=int((diff > 0).sum()),
            rig_resampling_2p5_97p5_rad=np.quantile(samples, [0.025, 0.975]).tolist(),
        )
    return dict(
        groups=groups,
        selected=selected,
        paired_selected_minus_baseline=paired,
        prior_overlap=list(PRIORS),
        metric_units="rad and s, dimensionless coverage",
    )


def evaluate():
    select_info = read(RESULTS / "selection.json")
    fit = load("fit")
    if select_info["inputs"] != {k: check_fit(k, fit) for k in FAIR if k != "nominal"}:
        raise ValueError("Inputs changed after validation")
    winner = select_info["selected"]
    cal = load("calibration")
    bands = {}
    for method in FAIR + PRIORS:
        outputs = predict(method, cal)
        bands[method] = interval(
            [(y - r.position)[1:] for y, r in zip(outputs, cal, strict=True)]
        )
    dump(RESULTS / "uncertainty.json", bands)
    if winner in ("motion", "bam-m3"):
        chosen = Model.load(MODELS / f"{winner}.json")
        source = {
            **chosen.provenance,
            "calibration": provenance(cal),
            "source_release": ARCHIVE_URL,
            "archive_sha256": ARCHIVE_SHA,
            "validation_source_ids": select_info["validation"]["source_ids"],
            "selection_metric": select_info["metric"],
        }
        model = replace(chosen, provenance=source, uncertainty=bands[winner])
        model.export(MODELS / "md300-hip.json")
    else:
        raise RuntimeError(f"Add a deployable adapter for the selected {winner} before scoring")
    # First read of held-out labels by the scoring phase, after model export.
    runs = load(*TEST)
    calibration_ids = set(select_info["validation"]["source_ids"])
    calibration_ids.update(
        r["source_sha256"] for key in ("fit", "calibration") for r in model.provenance[key]
    )
    if any(r.source_sha256 in calibration_ids for r in runs):
        raise ValueError("Test trajectory used for calibration")
    rows = []
    estimates = {}
    for method in FAIR + PRIORS:
        preds = predict(method, runs)
        metrics = []
        for r, y in zip(runs, preds, strict=True):
            if y[0] != r.position[0]:
                raise ValueError("Incorrect initialization")
            if method == winner:
                np.testing.assert_allclose(replay(model, r), y, rtol=0, atol=1e-9)
            item = score(r, y, bands[method])
            metrics.append(item)
            rows.append(
                dict(
                    method=method,
                    source=r.source_sha256,
                    family=r.family,
                    module=r.module,
                    kp=r.rig.kp,
                    payload_kg=r.rig.payload_mass,
                    **item,
                )
            )
        estimates[method] = metrics
        print(method, mean(metrics)["mae_rad"], flush=True)
    with (RESULTS / "trajectories.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dump(RESULTS / "summary.json", summarize(runs, estimates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test"))
    select() if parser.parse_args().stage == "select" else evaluate()
