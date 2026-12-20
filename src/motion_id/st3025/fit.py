"""Matched M3 and torque-limited fits on complete ST3025 acquisitions."""

import ctypes
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..fit import _disjoint, minimize
from ..records import digest, encode
from .plant import BOUNDS, Band, Model, Params, features, replay
from .records import Recording


@lru_cache(maxsize=1)
def accelerator():
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        raise RuntimeError("Fast fitting and fused stepping need cc on macOS or Linux")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "st3025.so"
        subprocess.run(
            [
                cc,
                "-std=c99",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("plant.c")),
                "-lm",
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
        arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        count = ctypes.c_size_t
        objective = lib.evaluate
        objective.argtypes = [arr, arr, count, count, arr, arr]
        objective.restype = ctypes.c_double
        hold = lib.sample_hold
        hold.argtypes = [arr, arr, ctypes.c_int, count, count, arr, *([ctypes.c_void_p] * 4)]
        hold.restype = ctypes.c_int
        return objective, hold


class Simulations:
    def __init__(self, runs, fast):
        self.runs = runs
        self.metrics = np.empty((len(runs), 3), dtype=float)
        self.fast = fast
        if fast:
            self.fn = accelerator()[0]
            logs = np.zeros((len(runs), 5 + 3 * max(map(len, runs))))
            for row, r in zip(logs, runs, strict=True):
                a = r.rig
                row[:5] = len(r), a.inertia, a.gravity, a.kp, a.voltage_v
                row[5 : 5 + 3 * len(r)].reshape(3, -1)[:] = r.command, r.enabled, r.position
            self.logs = logs
            self.predictions = np.empty_like(logs)
        else:
            self.predictions = []

    def evaluate(self, p):
        if self.fast:
            value = self.fn(
                p.vector(), self.logs, *self.logs.shape, self.metrics, self.predictions
            )
            return value if math.isfinite(value) else 999.0
        model = Model(p)
        try:
            self.predictions = [replay(model, r) for r in self.runs]
        except FloatingPointError:
            return 999.0
        total = 0.0
        for row, r, y in zip(self.metrics, self.runs, self.predictions, strict=True):
            e = abs(y[1:] - r.position[1:])
            row[:] = np.mean(e), e[-1], np.mean(e[-200:])
            total += row[0]
        return total / len(self.runs)

    def results(self):
        return [y[: len(r)].copy() for y, r in zip(self.predictions, self.runs, strict=True)]


def provenance(runs):
    return [
        dict(
            source_sha256=r.source_sha256,
            recording_sha256=digest(encode(r.payload())),
            family=r.family,
            samples=len(r),
            rig=r.rig.payload(),
        )
        for r in runs
    ]


def quantile(values, masks):
    if not any(np.any(m) for m in masks):
        raise ValueError("Calibration requires powered samples")
    vals = np.concatenate([x[m] for x, m in zip(values, masks, strict=True)])
    weights = np.concatenate([np.full(int(m.sum()), 1 / len(m)) for m in masks])
    order = np.argsort(vals, kind="stable")
    k = np.searchsorted(np.cumsum(weights[order]), 0.9 * weights.sum())
    return float(vals[order[min(k, len(vals) - 1)]])


def coefficients(runs, ys):
    x = np.vstack([features(r, y) for r, y in zip(runs, ys, strict=True)])
    e = np.concatenate([abs(r.position[1:] - y[1:]) for r, y in zip(runs, ys, strict=True)])
    floor = 0.003
    target = np.minimum(e, 0.30) - floor
    base = np.concatenate([np.full(len(r) - 1, 1 / (len(r) - 1)) for r in runs])
    beta = np.zeros(x.shape[1])
    for i in range(2):
        weight = base.copy() if not i else base / np.maximum(0.005, x @ beta + floor)
        weight /= weight.sum()
        gram = (x.T * weight) @ x + 0.002 * np.eye(len(beta))
        rhs = x.T @ (target * weight)
        for _ in range(100):
            for j in range(len(beta)):
                beta[j] = max(0.0, beta[j] + (rhs[j] - gram[j] @ beta) / gram[j, j])
    beta[0] += floor
    return tuple(beta.tolist())


def calibrate(model, records, coeff):
    errors = []
    for r in records:
        y = replay(model, r)
        e = abs(y[1:] - r.position[1:])
        if coeff is not None:
            e = e / (features(r, y) @ coeff)
        errors.append(e)
    all_points = [np.ones(len(e), dtype=bool) for e in errors]
    pooled = quantile(errors, all_points)
    if coeff is None:
        return Band((pooled, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0, 1.0, len(records), "constant")
    # Avoid fitting the drive-off tail from just a few falling-load events.
    powered = quantile(errors, [r.enabled[:-1] for r in records])
    return Band(coeff, powered, pooled, len(records), "conditional")


def envelope(runs):
    values = [
        {**r.rig.payload(), "duration_s": r.duration, "inertia_kg_m2": r.rig.inertia}
        for r in runs
    ]
    return {
        **{k: [min(t[k] for t in values), max(t[k] for t in values)] for k in values[0]},
        "gains": sorted({r.rig.kp for r in runs}),
        "command_rad": [
            float(min(r.command.min() for r in runs)),
            float(max(r.command.max() for r in runs)),
        ],
        "interpretation": "observed excitation and measured loads only, no safety guarantee",
    }


def fit(records, *, calibration=(), budget=1024, seed=42, variant="limited", fast=False):
    """Each pass predicts complete records. No estimated prehistory or teacher forcing."""
    train, cal = tuple(records), tuple(calibration)
    if not train or any(not isinstance(r, Recording) for r in (*train, *cal)):
        raise ValueError("Expected ST3025 recordings")
    if (
        type(budget) is not int
        or budget < 16
        or variant not in ("limited", "bam-m3", "weighted-m3")
    ):
        raise ValueError("Use limited, bam-m3 or weighted-m3 and at least 16 evaluations")
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid search seed")
    _disjoint((*train, *cal))
    probes = np.array(
        [r.duration >= 1 and np.abs(np.diff(r.command)).sum() >= 3 * r.duration for r in train]
    )
    weighted = variant != "bam-m3"
    conditional = variant == "limited" and bool(cal)
    if weighted and probes.sum() < 2:
        raise ValueError("Need two high-travel runs for the weighted loss, or choose bam-m3")
    initial = list(asdict(Params()).values())[:-1]
    if variant == "limited":
        initial.append(4.0)
    sims = Simulations(train, fast)

    def candidate(x):
        return Params(*map(float, x))

    def loss(x):
        mean = sims.evaluate(candidate(x))
        if not weighted or mean >= 999:
            return mean
        m = sims.metrics
        return float(
            mean + 0.50 * np.mean(m[probes, 0] + 0.25 * m[probes, 2] + 0.08 * m[probes, 1])
        )

    passes = budget - int(conditional)
    x, value = minimize(loss, initial, BOUNDS[: len(initial)], passes, seed)
    if value >= 999:
        raise ArithmeticError("Unstable fit")
    p = candidate(x)
    coeff = None
    if conditional:
        train_mae = sims.evaluate(p)
        coeff = coefficients(train, sims.results())
    else:
        train_mae = value if not weighted else None
    interval = calibrate(Model(p), cal, coeff) if cal else None
    info = dict(
        algorithm="bounded-cma-es/1",
        variant=variant,
        seed=seed,
        budget=budget,
        optimizer_passes=passes,
        residual_passes=int(conditional),
        calibration_passes=int(bool(cal)),
        fit_mae_rad=train_mae,
        loss_rad=value,
        weighted_objective=weighted,
        probe_sources=[r.source_sha256 for r, m in zip(train, probes, strict=True) if m],
        fit=provenance(train),
        calibration=provenance(cal),
        prior_training="no reused weights, architecture and loss chosen on development data",
        timing="5 ms, held commands, linear measurement labels",
    )
    return Model(p, interval, envelope(train), info)
