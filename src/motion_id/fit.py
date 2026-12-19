"""Whole-run calibration with a bounded, deterministic covariance search."""

from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .model import BOUNDS, Model, Params, SpeedResponse, replay
from .records import digest, encode


@lru_cache(maxsize=1)
def _accelerator():
    """Compile only the bundled C source in a fresh private directory, on opt-in."""
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("linux", "darwin"):
        raise RuntimeError("Fast fitting needs a C99 compiler on Linux or macOS")
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "loss.so")
        subprocess.run(
            [
                cc,
                "-std=c99",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("loss.c")),
                "-lm",
                "-o",
                path,
            ],
            check=True,
        )
        lib = ctypes.CDLL(path)
        fn = lib.simulate
        ptr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        fn.restype = None
        fn.argtypes = [ptr, *([ctypes.c_double] * 4), ptr, ptr, ctypes.c_size_t, ptr]
        obj = lib.objective
        obj.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_size_t, ptr]
        obj.restype = ctypes.c_double
        hold = lib.hold
        # Batch validates tensor shapes, contiguity and dtypes before passing
        # their storage addresses. The C call never retains an address.
        buf = ctypes.c_void_p
        hold.argtypes = [
            buf,
            buf,
            ctypes.c_size_t,
            ctypes.c_size_t,
            buf,
            buf,
            buf,
            buf,
            buf,
            buf,
            buf,
            ctypes.c_int,
        ]
        hold.restype = ctypes.c_int
        return fn, obj, hold


def _pack_params(params, response=None):
    factors = (response.ceiling, response.loss) if response else (0.0, 0.0)
    return np.array([*asdict(params).values(), *factors], dtype=np.float64)


class FastRollout:
    def __init__(self, r):
        self.fn = _accelerator()[0]
        self.args = (
            r.rig.kp,
            r.rig.inertia,
            r.rig.gravity,
            float(r.position[0]),
            np.ascontiguousarray(r.command),
            r.enabled.astype(np.float64),
            len(r),
        )
        self.size = len(r)

    def __call__(self, params, response=None):
        out = np.empty(self.size, np.float64)
        p = _pack_params(params, response)
        self.fn(p, *self.args, out)
        return out


def _fast_loss(records):
    width = max(map(len, records))
    batch = np.zeros((len(records), 4 + 3 * width))
    for row, r in zip(batch, records, strict=True):
        row[:4] = (r.rig.kp, r.rig.inertia, r.rig.gravity, len(r))
        row[4:].reshape(3, width)[:, : len(r)] = r.command, r.enabled, r.position
    packed = batch.ravel()
    buffer = np.empty(width)
    objective = _accelerator()[1]

    def evaluate(params):
        p = _pack_params(params)
        return objective(p, packed, len(records), width, buffer)

    return evaluate


def minimize(loss, initial, bounds, budget, seed):
    """Rank-based CMA-ES in normalized coordinates with projected candidates."""
    if type(budget) is not int or budget < 2:
        raise ValueError("Need at least two evaluations")
    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds, dtype=float).T
    mean = (np.asarray(initial) - lo) / (hi - lo)
    n = len(mean)
    lam = 4 + int(3 * math.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    eff = 1 / np.sum(w**2)
    cs = (eff + 2) / (n + eff + 5)
    cc = (4 + eff / n) / (n + 4 + 2 * eff / n)
    c1 = 2 / ((n + 1.3) ** 2 + eff)
    cmu = min(1 - c1, 2 * (eff - 2 + 1 / eff) / ((n + 2) ** 2 + eff))
    damp = 1 + 2 * max(0.0, math.sqrt((eff - 1) / (n + 1)) - 1) + cs
    chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    cov = np.eye(n)
    ps, pc = np.zeros(n), np.zeros(n)
    sigma = 0.12
    best = np.asarray(initial, dtype=float)
    best_loss = loss(best)
    calls = 1
    generation = 0
    while calls < budget:
        generation += 1
        ev, basis = np.linalg.eigh(cov)
        root = np.sqrt(np.maximum(ev, 1e-14))
        z = rng.normal(size=(min(lam, budget - calls), n))
        y = (z @ basis * root) @ basis.T
        pop = np.clip(mean + sigma * y, 0, 1)
        values = []
        for x in pop:
            trial = np.clip(lo + x * (hi - lo), lo, hi)
            value = loss(trial)
            calls += 1
            values.append(value)
            if value < best_loss:
                best, best_loss = trial, value
        if len(values) < mu:
            break
        top = pop[np.argsort(values, kind="stable")[:mu]]
        steps = (top - mean) / sigma
        step = w @ steps
        mean = w @ top
        white = ((step @ basis) / root) @ basis.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * eff) * white
        length = np.linalg.norm(ps)
        good = length / math.sqrt(1 - (1 - cs) ** (2 * generation)) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + good * math.sqrt(cc * (2 - cc) * eff) * step
        cov = (
            (1 - c1 - cmu + c1 * (1 - good) * cc * (2 - cc)) * cov
            + c1 * np.outer(pc, pc)
            + cmu * ((steps.T * w) @ steps)
        )
        sigma = max(1e-9, sigma * math.exp(cs / damp * (length / chi - 1)))
    if not np.isfinite(best_loss):
        raise ValueError("No finite fit")
    return best, best_loss


def _disjoint(records):
    sources, traces = set(), set()
    for r in records:
        sig = digest(r.position.tobytes() + r.command.tobytes() + r.enabled.tobytes())
        if r.source_sha256 in sources or sig in traces:
            raise ValueError("Duplicate recording across fit or calibration data")
        sources.add(r.source_sha256)
        traces.add(sig)


def provenance(records):
    return [
        {
            "source_sha256": r.source_sha256,
            "recording_sha256": digest(encode(r.payload())),
            "samples": len(r),
            "family": r.family,
            "rig": r.rig.payload(),
        }
        for r in records
    ]


def interval(errors):
    """Weighted empirical quantile, giving each held-out recording equal weight."""
    if not errors:
        return None
    a = np.concatenate([np.abs(e) for e in errors])
    weights = np.concatenate([np.full(len(e), 1 / (len(e) * len(errors))) for e in errors])
    order = np.argsort(a)
    cut = np.searchsorted(np.cumsum(weights[order]), 0.9)
    return {
        "method": "trajectory-balanced-absolute-residual",
        "target": 0.90,
        "radius_rad": float(a[order[cut]]),
        "trajectories": len(errors),
        "interpretation": "empirical marginal interval, no simultaneous or OOD guarantee",
    }


def _excited(r):
    """A full second or more averaging at least 3 rad/s of command travel."""
    return r.duration >= 1 and float(np.sum(np.abs(np.diff(r.command)))) >= 3 * r.duration


def _profile(base, probes, fast):
    """Profile two bounded coefficients on high-travel fit records only."""
    sims = [FastRollout(r) for r in probes] if fast else []
    best, best_loss = None, math.inf
    for rise in (0.0, 0.05, -0.05, 0.10, -0.10, 0.15, 0.20, 0.25, 0.30):
        for drag in (0.0, 0.05, -0.05, 0.10, -0.10, 0.15, -0.15):
            response = SpeedResponse(rise, drag)
            candidate = replace(base, response=response)
            scores = []
            for i, r in enumerate(probes):
                y = sims[i](base.params, response) if fast else replay(candidate, r)
                err = np.abs(y[1:] - r.position[1:])
                scores.append(
                    float(
                        err.mean()
                        + 0.60 * err[-200:].mean()
                        + 0.10 * err[-1]
                        + 0.25 * np.sqrt(np.mean(err**2))
                    )
                )
            # Shrink poorly identified, opposing effects toward a shared design
            # prior developed on the previous hip study. No per-device weights.
            loss = sum(scores) / len(scores) + 0.50 * ((rise - 0.15) ** 2 + (drag - 0.10) ** 2)
            if loss < best_loss:
                best, best_loss = response, loss
    if best is None:
        raise ValueError("No finite response fit")
    return best, best_loss


def fit(records, *, calibration=(), budget=1024, seed=42, fast=False, variant="auto"):
    """Fit whole recordings. With two fast runs and budget >=256, auto uses profiled.

    A profiled fit assigns 63 trials to the response and one final traversal
    to the uncertainty scale. The other variants retain the v0.1 estimator.
    Interval calibration is a separate pass on independent recordings.
    """
    records, calibration = list(records), list(calibration)
    if not records or variant not in ("auto", "motion", "bam-m3", "profiled"):
        raise ValueError("Need fit runs and a supported model variant")
    if type(budget) is not int or budget < 2:
        raise ValueError("Need at least two evaluations")
    _disjoint(records + calibration)
    output = records[0].rig.output
    if any(r.rig.output != output for r in records + calibration):
        raise ValueError("Do not mix different actuator outputs in one fit")
    probes = [r for r in records if _excited(r)]
    if variant == "auto":
        variant = "profiled" if len(probes) >= 2 and budget >= 256 else "bam-m3"
    if variant == "profiled" and (len(probes) < 2 or budget < 256):
        raise ValueError(
            "Profiled fitting needs two fast trajectories and at least 256 evaluations"
        )
    n = 12 if variant == "motion" else 10
    initial = list(asdict(Params()).values())[:n]
    accelerated = _fast_loss(records) if fast else None

    def unpack(x):
        values = list(map(float, x))
        if n == 10:
            values.extend([values[7], 1.0])
        return Params(*values)

    def loss(x):
        p = unpack(x)
        if accelerated:
            return accelerated(p)
        model = Model(p, output=output)
        total = 0.0
        for r in records:
            pred = replay(model, r)
            total += np.mean(np.abs(pred[1:] - r.position[1:]))
        return float(total / len(records))

    base_evals = budget - 64 if variant == "profiled" else budget
    best, value = minimize(loss, initial, BOUNDS[:n], base_evals, seed)
    info = dict(
        algorithm="bounded-cma-es/1",
        variant=variant,
        budget=budget,
        seed=seed,
        objective="mean per-run post-initial MAE [rad]",
        fit_mae_rad=value,
        fit=provenance(records),
        calibration=provenance(calibration),
        prior_training="none",
        preprocessor="first sample / 5 ms ZOH commands / linear labels",
    )

    def extent(seq):
        return [float(min(seq)), float(max(seq))]

    limits = dict(
        kp=extent([r.rig.kp for r in records]),
        load_inertia_kg_m2=extent([r.rig.inertia for r in records]),
        gravity_amplitude_nm=extent([r.rig.gravity for r in records]),
        goal_rad=[
            float(min(r.command.min() for r in records)),
            float(max(r.command.max() for r in records)),
        ],
        max_run_s=max(r.duration for r in records),
        interpretation="observed fit envelope, not a hardware safety rating",
    )
    model = Model(unpack(best), info, limits, output=output)
    if variant != "profiled":
        residuals = [(replay(model, r) - r.position)[1:] for r in calibration]
        return replace(model, uncertainty=interval(residuals))

    response, profile_loss = _profile(model, probes, fast)
    model = replace(model, response=response)
    preds = [
        FastRollout(r)(model.params, response) if fast else replay(model, r) for r in records
    ]
    info.update(
        algorithm="bounded-cma-es+speed-profile/1",
        objective="base trajectory MAE, then regularized fast-run error [rad]",
        fit_mae_rad=float(
            np.mean(
                [
                    np.mean(np.abs(y[1:] - r.position[1:]))
                    for y, r in zip(preds, records, strict=True)
                ]
            )
        ),
        base_fit_mae_rad=value,
        base_passes=base_evals,
        profile_candidates=63,
        residual_passes=1,
        profile_loss_rad=profile_loss,
        probe_sources=[r.source_sha256 for r in probes],
        probe_rule="duration >= 1 s, mean absolute command travel >= 3 rad/s",
        prior_training="no fitted weights reused",
        design_prior={
            "source": "v0.1 hip development",
            "ceiling": 0.15,
            "loss": 0.10,
            "penalty_rad": 0.50,
        },
    )
    if calibration:
        from .intervals import calibrate

        band = calibrate(records, preds, calibration, [replay(model, r) for r in calibration])
        model = replace(model, uncertainty=band)
    return model
