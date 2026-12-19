"""Charge each supplemental control for calibration before comparing it."""

import argparse
import math
from pathlib import Path

from motion_id.fit import interval
from motion_id.records import digest

from ..common import Measure
from . import controls
from .design import AXES
from .study import PLAN_SHA, Study, read, save, threads
from .train import CPU_LIMIT, RSS_LIMIT, inputs, paths, verify


def receipt(root, axis, method):
    return root / "results/v02" / f"cal-{axis}-{method}.json"


def costs(stage, fit):
    """Sum processing times, take the larger peak of two independent processes."""
    return dict(
        cpu_s=stage["cpu_s"] + fit.get("cpu_s", 0),
        wall_s=stage["wall_s"] + fit.get("wall_s", 0),
        peak_rss_mib=max(stage["process_peak_rss_mib"], fit.get("process_peak_rss_mib", 0)),
    )


def identify(root, axis, method, reference):
    if method == "nominal":
        return {}, None
    controls.verify_extra(root, axis, method, reference["fit"])
    _, report = paths(root, axis, method)
    return read(report), digest(report.read_bytes())


def check(item, axis, method, reference, trained, fit_sha):
    stage = item["measurement"]
    total = costs(stage, trained)
    n = reference["calibration"]["runs"]
    band = item["band"]
    if (
        method not in controls.EXTRAS
        or item["axis"] != axis
        or item["method"] != method
        or item["plan_sha256"] != PLAN_SHA
        or item["fit_sha256"] != fit_sha
        or item["model_sha256"] != trained.get("model_sha256")
        or item["calibration"] != reference["calibration"]
        or item["calibration_passes"] != 1
        or item["threads"] != threads()
        or item["torch_threads"] != (1 if method == "learned" else None)
        or band["trajectories"] != n
        or band["method"] != "trajectory-balanced-absolute-residual"
        or band["target"] != 0.90
        or not 0 < band["radius_rad"] < math.inf
        or item["combined"] != total
        or not 0 < stage["wall_s"] <= total["wall_s"] < math.inf
        or not 0 < stage["cpu_s"] <= total["cpu_s"] <= CPU_LIMIT
        or not 0 < stage["process_peak_rss_mib"] <= total["peak_rss_mib"] <= RSS_LIMIT
    ):
        raise ValueError(f"Stale or over-budget calibration for {axis}/{method}")
    return band


def verified_band(root, axis, method, reference):
    trained, sha = identify(root, axis, method, reference)
    return check(read(receipt(root, axis, method)), axis, method, reference, trained, sha)


def run(study, root, axis, method):
    path = receipt(root, axis, method)
    _, ref = verify(study, root, axis, "matched")
    trained, sha = identify(root, axis, method, ref)
    if path.exists():
        verified_band(root, axis, method, ref)
        print(axis, method, "verified existing calibration")
        return
    limits = threads()
    cal = study.development(axis, "calibration")
    torch_threads = None
    if method == "learned":
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch_threads = torch.get_num_threads()
    elif method in ("nominal", "sysid"):
        import mujoco  # noqa: F401
    with Measure() as timing:
        y = controls.predict(root, axis, method, cal)
        band = interval([(a - b.position)[1:] for a, b in zip(y, cal, strict=True)])
    report = dict(
        axis=axis,
        method=method,
        threads=limits,
        torch_threads=torch_threads,
        fit_sha256=sha,
        model_sha256=trained.get("model_sha256"),
        plan_sha256=PLAN_SHA,
        calibration=inputs(cal),
        calibration_passes=1,
        band=band,
        measurement=timing.stats,
        combined=costs(timing.stats, trained),
    )
    check(report, axis, method, ref, trained, sha)
    save(path, report)
    verified_band(root, axis, method, ref)
    print(axis, method, "including calibration", report["combined"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("axis", choices=AXES)
    p.add_argument("method", choices=controls.EXTRAS)
    a = p.parse_args()
    run(Study(a.archive), a.destination, a.axis, a.method)
