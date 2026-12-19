"""Shared definitions, limits, artifact IO, and timing for the benchmark."""

import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

from motion_id.dataset import load_split
from motion_id.fit import _disjoint
from motion_id.records import digest

DATA = Path("data")
RESULTS = Path("results")
MODELS = Path("models")
TEST = ("gain120", "sin_time_square", "gait_hip")
SEED = 42
BUDGET = 1024
CPU_LIMIT = 180.0
MEM_LIMIT = 2048.0


def load(*names):
    pinned = Path(__file__).with_name("split.json")
    actual = DATA / "manifest.json"
    if pinned.read_bytes() != actual.read_bytes():
        raise ValueError("Regenerate data from md300-data-v1. Split or content changed.")
    runs = [r for name in names for r in load_split(DATA, name)]
    _disjoint(runs)
    return runs


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(Path(path).read_bytes())


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


class Measure:
    def __enter__(self):
        self.start_wall = time.perf_counter()
        self.start_cpu = time.process_time()
        self.baseline = peak_mib()
        return self

    def __exit__(self, *_):
        peak = peak_mib()
        self.stats = {
            "wall_s": time.perf_counter() - self.start_wall,
            "cpu_s": time.process_time() - self.start_cpu,
            "process_peak_rss_mib": peak,
            "increase_over_prior_high_water_mib": peak - self.baseline,
        }


def inventory(runs):
    return dict(
        trajectories=len(runs),
        observed_seconds=sum(r.duration for r in runs),
        ticks=sum(len(r) - 1 for r in runs),
        source_ids=[r.source_sha256 for r in runs],
    )


def platform_info():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "os": platform.system(),
        "arch": platform.machine(),
        "thread_limits": {
            k: os.environ.get(k)
            for k in [
                "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            ]
        },
        "split_sha256": digest((DATA / "manifest.json").read_bytes()),
    }


THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def bounded(meta):
    """Recompute the acceptance checks even for a persisted report."""
    limits = meta["host"]["thread_limits"]
    return bool(
        all(limits.get(k) == "1" for k in THREAD_KEYS)
        and (meta["method"] != "learned" or meta.get("torch_threads") == 1)
        and meta["max_full_passes"] == BUDGET
        and meta["max_cpu_seconds"] == CPU_LIMIT
        and meta["max_rss_mib"] == MEM_LIMIT
        and 0 < meta["cpu_s"] <= CPU_LIMIT
        and 0 < meta["process_peak_rss_mib"] <= MEM_LIMIT
        and 0 < meta["passes"] <= BUDGET
        and np.isfinite(meta["fit_mae_rad"])
    )


def check_fit(method, runs):
    meta = read(RESULTS / f"fit-{method}.json")
    if (
        meta["method"] != method
        or meta["fit"] != inventory(runs)
        or meta["host"]["split_sha256"] != digest((DATA / "manifest.json").read_bytes())
        or meta["seed"] != SEED
        or meta["prior_training"] != "none"
        or not meta["within_budget"]
        or not bounded(meta)
    ):
        raise ValueError(f"Invalid budget, fit or split for {method}")
    fingerprint = digest((MODELS / f"{method}.json").read_bytes())
    if fingerprint != meta.get("model_sha256"):
        raise ValueError(f"Stale report or different parameters for {method}")
    return fingerprint
