"""Causal conditional prediction intervals in radians.

The scale is estimated on fit residuals. Separate drive-on and drive-off
quantiles use only calibration runs. The online variables are simulated, never observed.
"""

from __future__ import annotations

import math

import numpy as np

from .records import DT, number

CONSTANT = "trajectory-balanced-absolute-residual"
ADAPTIVE = "drive-stratified-absolute-residual/1"
FEATURES = ("floor", "speed", "tracking", "saturation", "speed_change_ema", "demand_ema")
NAMES = tuple(k for f in FEATURES for k in (f, f + "_inertia"))
MEMORY = ("speed_change_ema", "demand_ema", "last_enabled")
DUTY_GAIN = 0.001 * (180 / math.pi)
ZERO = (0.0, 0.0, 0.0)


def validate(band):
    if band is None:
        return
    if not isinstance(band, dict) or band.get("target") != 0.9:
        raise ValueError("Invalid coverage target")
    if band.get("method") == CONSTANT:
        if not number(band.get("radius_rad")) or band["radius_rad"] < 0:
            raise ValueError("Invalid interval radius")
    elif band.get("method") == ADAPTIVE:
        c = band.get("coefficients_rad")
        if (
            not isinstance(c, dict)
            or set(c) != set(NAMES)
            or any(not number(x) or not 0 <= x <= math.tau for x in c.values())
            or c["floor"] <= 0
            or not number(band.get("quantile"))
            or not 0 <= band["quantile"] <= 1e5
            or not number(band.get("disabled_radius_rad"))
            or not 0 <= band["disabled_radius_rad"] <= 1e5
            or type(band.get("trajectories")) is not int
            or band["trajectories"] <= 0
        ):
            raise ValueError("Invalid conditional interval")
    else:
        raise ValueError("Unknown uncertainty model")


def adaptive(band):
    return band is not None and band["method"] == ADAPTIVE


def _inertia(rig):
    return min(1.25, 140 * rig.inertia)


def coefficients(band, rig):
    """Reduce the learned scale to six constants plus the drive-off radius."""
    j = _inertia(rig)
    c = band["coefficients_rad"]
    return tuple(
        (c[name] + j * c[name + "_inertia"]) * band["quantile"] for name in FEATURES
    ) + (band["disabled_radius_rad"],)


def advance(memory, velocity_change, gap, kp, enabled):
    """One monitoring update at the end of a physical tick. No feedback."""
    activity, demand, _ = memory
    proxy = abs(gap) * kp * DUTY_GAIN if enabled else 0.0
    return (
        0.95 * activity + 0.05 * min(abs(velocity_change) / 1.5, 1.5),
        0.95 * demand + 0.05 * min(proxy, 1.5),
        float(enabled),
    )


def radius(coeffs, memory, speed, gap, kp):
    base, velocity, error, peak, change, effort, off = coeffs
    if not memory[2]:
        return off
    return (
        base
        + velocity * min(abs(speed) / 8, 2.0)
        + error * min(abs(gap) * 4, 1.0)
        + peak * min(1.0, max(0.0, abs(gap) * kp * DUTY_GAIN - 0.6))
        + change * memory[0]
        + effort * memory[1]
    )


def _ema(x):
    out = np.empty_like(x)
    value = 0.0
    for i, v in enumerate(x):
        value = 0.95 * value + 0.05 * v
        out[i] = value
    return out


def features(r, prediction):
    """Compute causal features for each *post*-initial sample of a replay."""
    y = np.asarray(prediction, dtype=np.float64)
    if y.shape != r.command.shape or not np.isfinite(y).all():
        raise ValueError("Expected a finite, complete prediction")
    # Backward differences exactly reconstruct the Euler output velocity
    # up to floating-point roundoff. A full recording starts at rest.
    v = np.diff(y) / DT
    gap = np.abs(y[1:] - r.command[:-1])
    proxy = gap * r.rig.kp * DUTY_GAIN * r.enabled[:-1]
    return np.column_stack(
        (
            np.ones(len(v)),
            np.minimum(np.abs(v) / 8, 2.0),
            np.minimum(gap * 4, 1.0),
            np.clip(proxy - 0.6, 0.0, 1.0),
            _ema(np.minimum(np.abs(np.diff(v, prepend=0.0)) / 1.5, 1.5)),
            _ema(np.minimum(proxy, 1.5)),
        )
    )


def radii(band, recording, prediction):
    """Return one half-width per sample, including the given initial pose."""
    if band is None:
        return None
    validate(band)
    if not adaptive(band):
        return np.full(len(recording), float(band["radius_rad"]))
    coeffs = coefficients(band, recording.rig)
    result = features(recording, prediction) @ coeffs[:6]
    result[~recording.enabled[:-1]] = coeffs[6]
    return np.r_[0.0, result]


def _regress(fit_runs, predictions):
    """Two projected ridge fits. Nonnegative coefficients keep scales positive."""
    arrays, errors, weights = [], [], []
    for r, y in zip(fit_runs, predictions, strict=True):
        x = features(r, y)
        arrays.append(np.stack((x, x * _inertia(r.rig)), axis=-1).reshape(len(x), -1))
        errors.append(np.abs(y[1:] - r.position[1:]))
        weights.append(np.full(len(x), 1 / len(x)))
    x = np.vstack(arrays)
    # Only the auxiliary scale regression clips outliers. All residuals
    # enter the final quantile, MAE, coverage and proper interval score.
    floor = 0.002
    y = np.minimum(np.concatenate(errors), 0.140) - floor
    w0 = np.concatenate(weights)
    beta = np.zeros(x.shape[1])
    for iteration in range(2):
        w = w0 if not iteration else w0 / np.maximum(x @ beta + floor, 0.004)
        w = w / w.sum()
        gram = (x.T * w) @ x + 0.004 * np.eye(len(beta))
        target = x.T @ (w * y)
        for _ in range(80):
            for j in range(len(beta)):
                delta = (target[j] - gram[j] @ beta) / gram[j, j]
                beta[j] = max(0.0, beta[j] + delta)
    beta[0] += floor
    return dict(zip(NAMES, beta.tolist(), strict=True))


def calibrate(fit_runs, predictions, calibration, held_predictions):
    """Calibrate a marginal 90% interval. Equal total weight per trajectory."""

    band = {
        "method": ADAPTIVE,
        "target": 0.9,
        "coefficients_rad": _regress(fit_runs, predictions),
        "quantile": 1.0,
        "disabled_radius_rad": 0.0,
        "trajectories": len(calibration),
        "fit_trajectories": len(fit_runs),
        "interpretation": "empirical marginal interval, no simultaneous or OOD guarantee",
    }
    errors, scales, masks, weights = [], [], [], []
    for r, y in zip(calibration, held_predictions, strict=True):
        e = np.abs(y[1:] - r.position[1:])
        errors.append(e)
        scales.append(features(r, y) @ coefficients(band, r.rig)[:6])
        masks.append(r.enabled[:-1])
        weights.append(np.full(len(e), 1 / len(e)))
    on = np.concatenate(masks)
    weight = np.concatenate(weights)
    err = np.concatenate(errors)

    def percentile(values, mask):
        # Each run gets unit total mass before conditioning. Fall back to
        # pooled calibration if one mode was never observed.
        if not mask.any():
            mask = np.ones_like(mask)
        v, w = values[mask], weight[mask]
        order = np.argsort(v, kind="stable")
        i = np.searchsorted(np.cumsum(w[order]), 0.90 * w.sum())
        return float(v[order[min(i, len(order) - 1)]])

    band.update(
        quantile=percentile(err / np.concatenate(scales), on),
        disabled_radius_rad=percentile(err, ~on),
        enabled_ticks=int(on.sum()),
        disabled_ticks=int((~on).sum()),
        pooled_fallback=bool(on.all() or not on.any()),
    )
    validate(band)
    return band
