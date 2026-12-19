"""Fit one model without reading any held-out members. Budget includes band learning."""

import argparse
import platform
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id import DT, Model, fit
from motion_id.records import ARCHIVE_SHA, ARCHIVE_URL, digest, encode

from .design import AXES
from .reference import fingerprint
from .study import PLAN_SHA, Study, read, save, threads

METHODS = ("legacy", "matched", "profiled")
PASS_LIMIT = 1024
CPU_LIMIT = 180.0
RSS_LIMIT = 2048.0


def paths(root, axis, method):
    return (
        root / "models" / "v02" / f"{axis}-{method}.json",
        root / "results" / "v02" / f"fit-{axis}-{method}.json",
    )


def budget_ok(report):
    return (
        report["passes"] == report["max_passes"] == PASS_LIMIT
        and report["calibration_passes"] == 1
        and 0 < report["cpu_s"] <= report["max_cpu_s"] == CPU_LIMIT
        and 0 < report["peak_rss_mib"] <= report["max_rss_mib"] == RSS_LIMIT
        and report["threads"] == threads()
    )


def manifest_ids(study, axis, method, role):
    split = "legacy" if method == "legacy" else "role"
    return [r["source"] for r in study.rows if r["axis"] == axis and r[split] == role]


def verify(study, root, axis, method):
    """Reject wrong input digests, stale weights and out-of-budget fits."""
    path, rpath = paths(root, axis, method)
    report = read(rpath)
    model = Model.load(path)
    meta = model.provenance
    variant = "profiled" if method == "profiled" else "bam-m3"
    if (
        digest(path.read_bytes()) != report["model_sha256"]
        or report["axis"] != model.output
        or model.output != axis
        or report["method"] != method
        or meta["variant"] != variant
        or report["plan_sha256"] != PLAN_SHA
        or meta["plan_sha256"] != PLAN_SHA
        or meta["archive_sha256"] != ARCHIVE_SHA
        or report["seed"] != 42
        or meta["seed"] != 42
        or report["passes"] != meta["budget"]
        or report["fit_mae_rad"] != meta["fit_mae_rad"]
        or not budget_ok(report)
        or not model.uncertainty
        or model.adaptive != (method == "profiled")
        or (model.response is not None) != (method == "profiled")
    ):
        raise ValueError(f"Invalid fit for {axis} {method}")
    for part in ("fit", "calibration"):
        ids = manifest_ids(study, axis, method, part)
        if (
            [r["source_sha256"] for r in meta[part]] != ids
            or report[part]["runs"] != len(ids)
            or report[part]["ticks"] != sum(study.index[k]["ticks"] for k in ids)
            or report[part]["source_list_sha256"] != digest(encode(ids))
        ):
            raise ValueError(f"Inconsistent {part} set")
    if method == "profiled":
        if meta["base_passes"] + meta["profile_candidates"] + meta[
            "residual_passes"
        ] != PASS_LIMIT or meta["probe_sources"] != [
            i
            for i in manifest_ids(study, axis, method, "fit")
            if study.index[i]["family"] == "sin_time_square"
        ]:
            raise ValueError("Wrong response calibration")
    return model, report


def inputs(runs):
    ids = [r.source_sha256 for r in runs]
    ticks = sum(len(r) - 1 for r in runs)
    return dict(
        runs=len(ids),
        ticks=ticks,
        seconds=ticks * DT,
        source_list_sha256=digest(encode(ids)),
        signal_sha256=fingerprint(runs),
    )


def train(study, root, axis, method):
    mpath, rpath = paths(root, axis, method)
    if mpath.exists() or rpath.exists():
        raise FileExistsError("Choose a fresh destination")
    limits = threads()
    fit_runs = study.development(axis, "fit", legacy=method == "legacy")
    cal = study.development(axis, "calibration")
    variant = "profiled" if method == "profiled" else "bam-m3"
    start = time.perf_counter()
    cpu = time.process_time()
    compiler = resource.getrusage(resource.RUSAGE_CHILDREN)
    m = fit(fit_runs, calibration=cal, budget=PASS_LIMIT, seed=42, variant=variant, fast=True)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu = child.ru_utime + child.ru_stime - compiler.ru_utime - compiler.ru_stime
    elapsed_cpu = time.process_time() - cpu
    elapsed_wall = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )
    m = replace(
        m,
        provenance={
            **m.provenance,
            "archive_sha256": ARCHIVE_SHA,
            "source_release": ARCHIVE_URL,
            "plan_sha256": PLAN_SHA,
            "acquisition": "original" if method == "legacy" else "mixed",
        },
    )
    meta = m.provenance
    report = dict(
        method=method,
        axis=axis,
        plan_sha256=PLAN_SHA,
        fit=inputs(fit_runs),
        calibration=inputs(cal),
        fit_mae_rad=meta["fit_mae_rad"],
        seed=meta["seed"],
        passes=meta.get("base_passes", meta["budget"])
        + meta.get("profile_candidates", 0)
        + meta.get("residual_passes", 0),
        calibration_passes=1,
        max_passes=PASS_LIMIT,
        max_cpu_s=CPU_LIMIT,
        max_rss_mib=RSS_LIMIT,
        cpu_s=elapsed_cpu,
        child_cpu_s=child_cpu,
        wall_s=elapsed_wall,
        peak_rss_mib=rss,
        python=platform.python_version(),
        numpy=np.__version__,
        machine=platform.machine(),
        platform=platform.system(),
        threads=limits,
    )
    if not budget_ok(report):
        raise RuntimeError(f"Exceeded fit limits {report}")
    save(mpath, m.payload())
    report["model_sha256"] = digest(mpath.read_bytes())
    save(rpath, report)
    verify(study, root, axis, method)
    print(
        axis,
        method,
        "MAE",
        meta["fit_mae_rad"],
        "CPU",
        elapsed_cpu,
        "wall",
        elapsed_wall,
        "RSS",
        rss,
        "response",
        m.response,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("axis", choices=AXES)
    parser.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    train(Study(args.archive), args.destination, args.axis, args.method)
