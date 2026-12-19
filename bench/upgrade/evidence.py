"""Reconstruct input, calibration, timing and movement claims before selection."""

import math
import statistics
from dataclasses import asdict
from pathlib import Path

import motion_id
from motion_id.fit import provenance
from motion_id.records import digest, encode

from . import controls, extra_bands
from .design import AXES
from .study import PLAN_SHA, read, threads
from .train import METHODS, inputs, paths, verify

# Use small constants here to allow score verification without compiling the
# optional CPU kernel or importing the policy trainer.
ARMS = ["v01", "matched", "point", "profiled"]
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)) * 6
CEILING = 1.05
REFERENCE_TREE = "2048d99787d44f6ec6300a647759bc8fca6f97042c56bcd52ca88cf69da556cb"


def runtime_digest():
    """Cover both transition kernels and the complete timed actor-critic driver."""
    bench = Path(__file__).resolve().parents[1]
    package = Path(motion_id.__file__).resolve().parent
    paths = [bench / "policy.py", bench / "upgrade" / "performance.py"]
    paths.extend(
        package / name for name in ("loss.c", "batch.py", "intervals.py", "fit.py", "model.py")
    )
    return digest(encode({p.name: digest(p.read_bytes()) for p in paths}))


def training_report(report, axis, models, isolated=None):
    arms = [isolated] if isolated else ARMS
    orders = [[isolated]] * 5 if isolated else [[ARMS[i] for i in t] for t in ORDERS]
    block_size = 128 * 40 * 4
    if (
        report["models"] != models
        or report["axis"] != axis
        or report["arms"] != arms
        or report["threads"] != threads()
        or report["reference_tree"] != REFERENCE_TREE
        or report["runtime_sha256"] != runtime_digest()
        or report["torch_threads"] != 1
        or report["interop_threads"] != 1
        or report["envs"] != 128
        or report["decisions"] != 40
        or report["ticks_per_decision"] != 4
        or report["warmup_updates"] != 2
        or report["updates_per_block"] != 4
        or report["samples_per_arm"] != block_size * len(orders)
        or report["ticks_per_arm"] != 4 * report["samples_per_arm"]
        or not 0 < report["peak_rss_mib"] <= 2048
        or report["cpu_ratio_ceiling"] != CEILING
        or not 0 <= report["max_same_dynamics_difference"] <= 1e-8
        or any(not 0 < report["delta_l2"][k] < math.inf for k in arms)
    ):
        raise ValueError(f"Unmatched policy workload for {axis}")
    blocks = report["blocks"]
    rates = {arm: {"samples_s": [], "samples_cpu_s": []} for arm in arms}
    for row, expected in zip(blocks, orders, strict=True):
        if row["order"] != expected or set(row["measurements"]) != set(arms):
            raise ValueError("Missing or reordered block")
        for arm in arms:
            m = row["measurements"][arm]
            if (
                len(m["trace"]) != 4
                or any(len(r) != 2 or not all(map(math.isfinite, r)) for r in m["trace"])
                or ((arm in ("profiled", "matched")) != (m["end_radius_mean_rad"] is not None))
            ):
                raise ValueError("Missing learning or interval evidence")
            for rate, timer in (("samples_s", "wall_s"), ("samples_cpu_s", "cpu_s")):
                if not 0 < m[timer] < math.inf or not math.isclose(
                    m[rate], block_size / m[timer], rel_tol=1e-11
                ):
                    raise ValueError("Rate differs from raw duration")
                rates[arm][rate].append(m[rate])
        if not isolated:
            for a, b in (("v01", "matched"), ("point", "profiled")):
                x, y = [row["measurements"][k]["trace"] for k in (a, b)]
                if any(
                    abs(u - v) > 1e-8
                    for t, s in zip(x, y, strict=True)
                    for u, v in zip(t, s, strict=True)
                ):
                    raise ValueError("Interval calculation changed learning traces")
    for arm in arms:
        for r, values in rates[arm].items():
            if not math.isclose(
                statistics.median(values), report["rates"][arm][r]["median"], rel_tol=1e-11
            ):
                raise ValueError("Bad throughput summary")
    if isolated:
        return None
    for arm in ARMS[:-1]:
        for timer in ("cpu_s", "wall_s"):
            times = [r["measurements"] for r in blocks]
            ratio = statistics.median(m["profiled"][timer] / m[arm][timer] for m in times)
            if not math.isclose(
                ratio, report["profiled_time_over"][arm][timer]["median"], rel_tol=1e-11
            ):
                raise ValueError("Bad paired time ratio")
    eligible = report["profiled_time_over"]["v01"]["cpu_s"]["median"] <= CEILING
    if report["within_paired_margin"] != eligible:
        raise ValueError("Incorrect runtime qualification")
    return eligible


def wheel_check(report, reference, m, which):
    if (
        reference["parameters"] != asdict(m.params)
        or reference["version"] != "0.1.0"
        or reference["axis"] != m.output
        or reference["plan_sha256"] != PLAN_SHA
        or reference["split"] != ("legacy" if which == "legacy" else "role")
        or reference["signal_sha256"] != report["fit"]["signal_sha256"]
        or reference["sources"] != [r["source_sha256"] for r in m.provenance["fit"]]
        or reference["passes"] != 1024
        or reference["seed"] != 42
        or reference["threads"] != threads()
        or not 0 < reference["cpu_s"] <= 180
        or not 0 < reference["peak_rss_mib"] <= 2048
        or not math.isclose(reference["fit_mae_rad"], report["fit_mae_rad"], rel_tol=1e-10)
    ):
        raise ValueError("Original v0.1.0 wheel and M3 fit disagree")


def check(study, root, axis, *, full_signals=False):
    """Pin all the evidence a selection depends on, then recheck before scoring."""
    if axis not in AXES:
        raise ValueError("Unsupported device")
    models = {}
    reports = {}
    files = []
    folder = root / "results" / "v02"
    for method in METHODS:
        m, r = verify(study, root, axis, method)
        models[method], reports[method] = m, r
        files.extend(paths(root, axis, method))
        if method != "profiled":
            path = folder / f"wheel-{axis}-{method}.json"
            wheel_check(r, read(path), m, method)
            files.append(path)
    if reports["profiled"]["fit"] != reports["matched"]["fit"] or any(
        r["calibration"] != reports["profiled"]["calibration"] for r in reports.values()
    ):
        raise ValueError("Calibration or fitting membership mismatch")
    if full_signals:
        cal = study.development(axis, "calibration")
        for legacy in (False, True):
            train = study.development(axis, "fit", legacy=legacy)
            for name in ("legacy",) if legacy else ("matched", "profiled"):
                rep = reports[name]
                if rep["fit"] != inputs(train) or rep["calibration"] != inputs(cal):
                    raise ValueError("Stored fit recordings do not match archive")
                for key, rs in (("fit", train), ("calibration", cal)):
                    if provenance(rs) != models[name].provenance[key]:
                        raise ValueError("Stored signal or geometry changed")
    for key in controls.EXTRAS:
        extra_bands.verified_band(root, axis, key, reports["matched"])
        files.append(extra_bands.receipt(root, axis, key))
        if key in controls.TRAINED:
            files.extend(paths(root, axis, key))
    fingerprints = {k: reports[k]["model_sha256"] for k in ("matched", "profiled")}
    path = folder / f"training-{axis}.json"
    eligible = training_report(read(path), axis, fingerprints)
    files.append(path)
    for arm in ("v01", "profiled"):
        path = folder / f"training-{axis}-{arm}.json"
        training_report(read(path), axis, fingerprints, arm)
        files.append(path)
    snapshot = {str(p.relative_to(root)): digest(p.read_bytes()) for p in files}
    return models, eligible, snapshot
