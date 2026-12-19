"""Repeat the point-estimator comparison with the original v0.1.0 wheel.

Run with python -I from a v0.1.0 environment. The adapter supplies rig
geometry and SI measurements to the old resampler without relabeling bus
addresses or substituting a hip parameter file. Never reads test members.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

import motion_id
from motion_id import Rig, fit
from motion_id.records import ARCHIVE_SHA, _sample, digest

PLAN = Path(__file__).with_name("plan.json")
NAMES = ("side", "hip", "knee")
FIELDS = ("timestamp", "goal_position", "torque_enable", "position")
THREADS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


def record(z, row):
    raw = z.read(row["member"])
    if digest(raw) != row["source"]:
        raise ValueError("Source changed")
    d = json.loads(raw)
    if (
        d["servo_id"] != 7 + NAMES.index(row["axis"])
        or d["sample_scheme"] != "set_pos_reply_lag1"
        or d["trajectory"] != row["family"]
        or d["kp"] != row["kp"]
    ):
        raise ValueError("Protocol mismatch")
    for key, expected in dict(
        at32_control_mode=1,
        at32_pwm_scale=0.001,
        at32_ki_position=0,
        at32_max_pwm_duty_cycle=0.99,
        at32_kd_position=400,
        at32_kp_position=d["kp"],
        cur_cap_ma=1500,
        supply_v=12,
    ).items():
        if not math.isclose(d[key], expected, rel_tol=1e-6):
            raise ValueError(f"Different bench settings at {key}")
    rig = Rig(
        d["kp"],
        d["geometry_arm_mass"],
        d["geometry_arm_length"],
        d["geometry_payload_mass"],
        d["geometry_payload_offset"],
        d["geometry_payload_inertia"],
    )
    channels = [[s[f] for s in d["entries"]] for f in FIELDS]
    r = _sample(*channels, rig, d["trajectory"], str(d["module"]), digest(raw))
    if len(r) - 1 != row["ticks"]:
        raise ValueError("Length changed")
    return r


def fingerprint(runs):
    h = hashlib.sha256()
    for r in runs:
        h.update(r.source_sha256.encode())
        for a in (r.command, r.enabled, r.position):
            h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def run(archive, axis, split, out):
    if motion_id.__version__ != "0.1.0" or not sys.flags.isolated:
        raise RuntimeError("Run via python -I from the v0.1.0 wheel environment")
    if digest(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("Archive mismatch")
    limits = {k: os.environ.get(k) for k in THREADS}
    if any(v != "1" for v in limits.values()):
        raise ValueError("Use one CPU thread")
    table = json.loads(PLAN.read_text())
    rows = [r for r in table if r["axis"] == axis and r[split] == "fit"]
    if len(rows) != {"hip": 48, "side": 45, "knee": 41}[axis]:
        raise ValueError("Unexpected fit partition")
    if any(r["role"] in ("gain", "sweep", "family") for r in rows):
        raise ValueError("Test input in fitting")
    with zipfile.ZipFile(archive) as z:
        fit_runs = [record(z, row) for row in rows]
    t = time.process_time()
    w = time.perf_counter()
    m = fit(fit_runs, variant="bam-m3", fast=True, budget=1024, seed=42)
    cpu_s = time.process_time() - t
    wall_s = time.perf_counter() - w
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )
    if not 0 < cpu_s <= 180 or not 0 < peak <= 2048:
        raise RuntimeError("Exceeded fit budget")
    report = dict(
        axis=axis,
        split=split,
        method="bam-m3",
        version=motion_id.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.system(),
        machine=platform.machine(),
        plan_sha256=digest(PLAN.read_bytes()),
        signal_sha256=fingerprint(fit_runs),
        sources=[r.source_sha256 for r in fit_runs],
        ticks=sum(len(r) - 1 for r in fit_runs),
        parameters=asdict(m.params),
        fit_mae_rad=m.provenance["fit_mae_rad"],
        seed=42,
        passes=1024,
        cpu_s=cpu_s,
        wall_s=wall_s,
        peak_rss_mib=peak,
        threads=limits,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(axis, split, report["fit_mae_rad"], cpu_s, wall_s, peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("axis", choices=NAMES)
    parser.add_argument("split", choices=("legacy", "role"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.archive, args.axis, args.split, args.out)
