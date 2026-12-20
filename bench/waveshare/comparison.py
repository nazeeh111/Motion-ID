"""Shared validation and test calculations. Controllers see the first pose only."""

import numpy as np

from motion_id.st3025 import Model, Params, replay, score
from motion_id.st3025.fit import Simulations

from ..upgrade.metrics import aggregate
from . import controls
from .plan import PRIMARY, SWEEP
from .reference import upstream
from .study import METHODS, verify

ALL = (*METHODS, *controls.CONTROLS)


def load(study, root):
    subjects = {k: verify(study, root, k)[0] for k in METHODS}
    _, ref = verify(study, root, "bam-m3")
    for method in controls.CONTROLS:
        data, band = controls.verify(root, method, ref["fit"], ref["calibration"])
        # This object supplies only the calibrated interval for the external plant.
        subjects[method] = (data, Model(Params(), band))
    return subjects


def predict(method, subjects, runs, *, crosscheck=False):
    discrepancies = {}
    if method in METHODS:
        m = subjects[method]
        ys = [replay(m, r) for r in runs]
        if crosscheck:
            fast = Simulations(runs, True)
            if fast.evaluate(m.params) >= 999:
                raise ValueError("Diverged on replay")
            checks = {"c": fast.results()}
            if method in ("bam-m3", "weighted-m3"):
                checks["bam"] = upstream(m, runs)
            for k, ref in checks.items():
                gap = max(float(np.max(abs(y - a))) for y, a in zip(ys, ref, strict=True))
                if not gap < 1e-9:
                    raise ValueError(f"{method} differs from {k} by {gap}")
                discrepancies[k] = gap
    else:
        data, m = subjects[method]
        ys = controls.predict(method, data, runs)
    for r, y in zip(runs, ys, strict=True):
        if len(y) != len(r) or r.position[0] != y[0] or not np.isfinite(y).all():
            raise ValueError("Wrong start or incomplete trajectory")
    return ys, [m.radii(r, y) for r, y in zip(runs, ys, strict=True)], discrepancies


def measured(subject, method, r, y, w):
    m = subject if method in METHODS else subject[1]
    q = score(m, r, y)
    if (w < 0).any() or not np.isfinite(w).all():
        raise ValueError("Invalid band")
    error = np.abs(y - r.position)[1:]
    q.update(
        max_abs_rad=float(error.max()),
        abs_coverage_gap=abs(q["coverage"] - 0.9),
        final_second_coverage=float(np.mean(error[-200:] <= w[1:][-200:])),
    )
    if not np.isfinite(list(q.values())).all():
        raise ValueError("Invalid metrics")
    return q


def summarize(roles, values, *, validation=False):
    if validation:
        splits = dict(
            all=list(range(len(roles))),
            sweep=[j for j, r in enumerate(roles) if r["family"] == SWEEP],
        )
    else:
        splits = {"all": [j for j, r in enumerate(roles) if r["role"] in PRIMARY]}
        for name in (*PRIMARY, "passive"):
            splits[name] = [j for j, r in enumerate(roles) if r["role"] == name]
        for gain in (4, 8, 16, 32):
            splits[f"sweep_kp{gain}"] = [i for i in splits["sweep"] if roles[i]["kp"] == gain]
        splits["heavy_sweep"] = [i for i in splits["sweep"] if roles[i]["rank"] >= 4]
    return {
        k: {m: aggregate([rows[j] for j in idx]) for m, rows in values.items()}
        for k, idx in splits.items()
    }


def criteria(groups, runtime_ok):
    """All qualifications are required, no post-test threshold search."""
    a, b = groups["all"], groups["sweep"]
    m, q = "bam-m3", "limited"
    return dict(
        sweep_endpoint=b[q]["abs_drift_rad"] < b[m]["abs_drift_rad"],
        coverage_gap=a[q]["gap"] < a[m]["gap"],
        interval_score=a[q]["interval_score_rad"] < a[m]["interval_score_rad"],
        all_mae=a[q]["mae_rad"] <= 1.05 * a[m]["mae_rad"],
        sweep_tail=b[q]["final_second_mae_rad"] <= 1.05 * b[m]["final_second_mae_rad"],
        training_cost=bool(runtime_ok),
    )
