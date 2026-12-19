"""Compare on validation only and freeze both the chosen model and all controls."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id import Model, replay
from motion_id.fit import interval
from motion_id.records import digest

from . import controls, extra_bands
from .design import AXES, CHIRP
from .evidence import check
from .metrics import aggregate, measured
from .study import PLAN_SHA, Study, read, save, threads
from .train import METHODS, paths

EXTERNAL = ("published-m3", "published-m6")
RANKED = (*METHODS, *controls.EXTRAS)
CANDIDATES = (*RANKED, "profiled-fixed", *EXTERNAL)
RULE = "MAE(all) + 0.5 MAE(sweep) + 0.25 MAE(sweep final second) + 0.10 mean absolute sweep endpoint"
SELECTION = "results/v02/selection.json"


def predict(root, axis, method, runs, models):
    if method in ("matched", "legacy", *EXTERNAL):
        from ..bam_reference import predict as upstream

        if method in EXTERNAL:
            return upstream(runs, prior=method.split("-")[1])
        direct = [replay(models[method], r) for r in runs]
        ref = upstream(runs, refit=models[method])
        for a, b in zip(direct, ref, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
        return direct
    if method in ("profiled", "profiled-fixed"):
        return [replay(models["profiled"], r) for r in runs]
    return controls.predict(root, axis, method, runs)


def evaluate_validation(root, axis, models, cal, val, methods=CANDIDATES):
    scores, bands = {}, {}
    for method in methods:
        if method in METHODS:
            band = models[method].uncertainty
        elif method in controls.EXTRAS:
            band = extra_bands.verified_band(
                root, axis, method, read(paths(root, axis, "matched")[1])
            )
        else:
            fitted = predict(root, axis, method, cal, models)
            band = interval([(y - r.position)[1:] for y, r in zip(fitted, cal, strict=True)])
        ys = predict(root, axis, method, val, models)
        rows = [measured(r, y, band) for r, y in zip(val, ys, strict=True)]
        all_metrics = aggregate(rows)
        sweep = aggregate([row for row, r in zip(rows, val, strict=True) if r.family == CHIRP])
        loss = (
            all_metrics["mae_rad"]
            + 0.50 * sweep["mae_rad"]
            + 0.25 * sweep["final_second_mae_rad"]
            + 0.10 * sweep["abs_drift_rad"]
        )
        scores[method] = dict(all=all_metrics, sweep=sweep, loss_rad=loss)
        bands[method] = band
        print(axis, method, "validation", round(loss * 1000, 3), "mrad", flush=True)
    return scores, bands


def choose(scores, within_margin):
    """Protect whole-run accuracy and the tail against endpoint-only gains."""
    base = scores["matched"]
    allowed = ["matched"]
    for k in RANKED:
        if k == "matched" or (k == "profiled" and not within_margin):
            continue
        s = scores[k]
        if (
            s["all"]["mae_rad"] <= 1.05 * base["all"]["mae_rad"]
            and s["sweep"]["abs_drift_rad"] < base["sweep"]["abs_drift_rad"]
            and s["sweep"]["final_second_mae_rad"] < base["sweep"]["final_second_mae_rad"]
            and s["all"]["interval_score_rad"] <= base["all"]["interval_score_rad"]
        ):
            allowed.append(k)
    return min(allowed, key=lambda k: scores[k]["loss_rad"]), allowed


def deploy_model(model, study, validation, method):
    members = {
        r["source_sha256"]: study.index[r["source_sha256"]]["member"]
        for part in ("fit", "calibration")
        for r in model.provenance[part]
    }
    return replace(
        model,
        provenance={
            **model.provenance,
            "raw_members": members,
            "validation_source_ids": validation,
            "selection_metric": RULE,
            "chosen_method": method,
        },
    )


def asset(root, axis):
    return root / "src" / "motion_id" / "assets" / f"{axis}.json"


def select_axis(study, root, axis):
    models, eligible, files = check(study, root, axis, full_signals=True)
    cal = study.development(axis, "calibration")
    val = study.development(axis, "validation")
    val_ids = [r.source_sha256 for r in val]
    scores, bands = evaluate_validation(root, axis, models, cal, val)
    chosen, allowed = choose(scores, eligible)
    if chosen not in models:
        raise RuntimeError(f"Implement the winning {chosen} adapter before test scoring")
    deployed = deploy_model(models[chosen], study, val_ids, chosen)
    target = asset(root, axis)
    save(target, deployed.payload())
    if Model.load(target).payload() != deployed.payload():
        raise ValueError("Failed to reload deployable model")
    if files != check(study, root, axis)[2]:
        raise RuntimeError("Inputs changed during selection")
    return dict(
        selected=chosen,
        qualified=allowed,
        validation=val_ids,
        within_runtime=eligible,
        bands=bands,
        scores=scores,
        files=files,
        model_sha256=digest(target.read_bytes()),
    )


def locked(study, root, axis, *, full_signals=False):
    """Require the frozen evidence, selection, and deployed model before test access."""
    data = read(root / SELECTION)
    if data["plan_sha256"] != PLAN_SHA or data["rule"] != RULE:
        raise ValueError("Different selection protocol")
    selection = data["outputs"][axis]
    models, eligible, files = check(study, root, axis, full_signals=full_signals)
    chosen, allowed = choose(selection["scores"], eligible)
    target = asset(root, axis)
    val_ids = [
        r["source"] for r in study.rows if r["axis"] == axis and r["role"] == "validation"
    ]
    if (
        files != selection["files"]
        or chosen != selection["selected"]
        or allowed != selection["qualified"]
        or val_ids != selection["validation"]
        or eligible != selection["within_runtime"]
        or digest(target.read_bytes()) != selection["model_sha256"]
        or deploy_model(models[chosen], study, val_ids, chosen).payload()
        != Model.load(target).payload()
        or any(selection["bands"][m] != models[m].uncertainty for m in METHODS)
    ):
        raise ValueError("Selection or calibrated model no longer matches")
    return models, selection


def select(study, root):
    threads()
    outputs = {a: select_axis(study, root, a) for a in AXES}
    report = dict(
        plan_sha256=PLAN_SHA,
        rule=RULE,
        outputs=outputs,
        overlap_diagnostics=list(EXTERNAL),
        calibration_ablation="profiled-fixed",
    )
    save(root / SELECTION, report)
    print("Selected", {k: v["selected"] for k, v in outputs.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    select(Study(args.archive), args.destination)
