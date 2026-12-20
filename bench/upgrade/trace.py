"""Build the standalone viewer from validated full-resolution rollouts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from motion_id import DT

from .design import TEST, verified_plan
from .examples import write
from .select import CANDIDATES
from .study import read
from .verify import verify

NAMES = {
    "matched": "M3 · mixed schedule",
    "legacy": "M3 · original schedule",
    "nominal": "Nominal MuJoCo",
    "sysid": "MuJoCo SysID",
    "learned": "History MLP",
    "motion": "Extended friction model",
    "profiled-fixed": "Speed curve · fixed interval",
    "profiled": "Speed curve · adaptive interval",
    "published-m3": "BAM M3 · overlapping data",
    "published-m6": "BAM M6 · overlapping data",
}
FAMILIES = {
    "sin_time_square": "Frequency sweep",
    "gait_hip": "Hip gait",
    "gait_knee": "Knee gait",
    "abd_sweep": "Abduction sweep",
    "lift_and_drop": "Lift and release",
    "sin_sin": "Nested sine",
    "up_and_down": "Reversal",
}


def compact(x):
    """Integer increments in microradians. Quantize before differencing."""
    v = np.rint(np.asarray(x) * 1e6).astype("int64")
    if not np.isfinite(x).all() or np.max(np.abs(v)) > 2**40:
        raise ValueError("Invalid plot series")
    return np.diff(v, prepend=0).tolist()


def summary(y, q, w):
    e = np.abs(y[1:] - q[1:])
    return dict(
        mae_rad=e.mean(),
        abs_drift_rad=e[-1],
        final_second_mae_rad=e[-200:].mean(),
        coverage=np.mean(e <= w[1:]),
        width_rad=2 * w[1:].mean(),
        interval_score_rad=np.mean(2 * w[1:] + 20 * np.maximum(e - w[1:], 0)),
    )


def one(row, z, load, method, check=None):
    q = z["measured"]
    if len(q) != row["ticks"] + 1 or not np.array_equal(z["profiled"], z["selected"]):
        raise ValueError("Wrong run or selected prediction")
    item = dict(
        axis=row["axis"],
        role=row["role"],
        rank=row["rank"],
        cell=row["cell"],
        source=row["source"],
        member=row["member"],
        kp=row["kp"],
        family=FAMILIES[row["family"]],
        grams=round(load["payload_mass"] * 1000, 2),
        mm=round(load["arm_length"] * 1000, 3),
        method=method,
        q=compact(q),
        u=compact(z["goal"]),
        on=z["enabled"].astype(int).tolist(),
        fits={},
    )
    for name in CANDIDATES:
        y, w = z[name], z[name + "_radius"]
        if y[0] != q[0] or len(w) != len(q) or (w < 0).any():
            raise ValueError("Invalid trace")
        stats = summary(y, q, w)
        if check is not None:
            record = check[(row["source"], name)]
            for k, v in stats.items():
                np.testing.assert_allclose(v, float(record[k]), atol=1e-12, rtol=0)
        # The center is identical in the fixed-width ablation.
        if name == "profiled-fixed":
            np.testing.assert_array_equal(z["profiled"], y)
        item["fits"][name] = dict(
            y=None if name == "profiled-fixed" else compact(y),
            band=float(w[0]) if np.ptp(w) == 0 else compact(w),
            stats={k: float(v) for k, v in stats.items()},
        )
    return item


def render(items, out, waveshare=None):
    template = Path(__file__).with_name("trace.html").read_text()
    data = dict(methods=NAMES, dt=DT, series=items)
    if waveshare:
        from ..waveshare.viewer import LABELS, series

        data["st3025"] = LABELS
        items.extend(series(waveshare))
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    token = "/*MOTION_DATA*/"
    if template.count(token) != 1:
        raise ValueError("Template mismatch")
    write(out, template.replace(token, raw.replace("<", "\\u003c")).encode())


def run(root, out, waveshare=None):
    verify(root)
    audit = read(root / "results/v02/audit.json")["measurements"]
    selected = read(root / "results/v02/deployment.json")["outputs"]
    with (root / "results/v02/trajectories.csv").open(newline="") as f:
        by_key = {(r["source"], r["method"]): r for r in csv.DictReader(f)}
    items = []
    for row in verified_plan():
        if row["role"] not in TEST:
            continue
        axis = row["axis"]
        with np.load(
            root / "local/v02-traces" / (row["source"] + ".npz"), allow_pickle=False
        ) as z:
            cell = audit[axis]["loads"][str(row["cell"])]
            item = one(row, z, cell["geometry"], selected[axis]["selected"], by_key)
            items.append(item)
    if len(items) != 254:
        raise ValueError("Incomplete viewer")
    render(items, out, waveshare)
    print("Verified all displayed scores", len(items), "runs", out.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--waveshare", type=Path, help="Also include the verified ST3025 traces")
    a = p.parse_args()
    run(a.root, a.out, a.waveshare)
