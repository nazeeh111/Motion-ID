"""Regression tests for both model identity and CPU ceilings."""

from pathlib import Path

import pytest

from bench import common
from motion_id import Model, Params, Recording
from motion_id.records import digest

ROOT = Path(__file__).resolve().parents[1]


def test_report_binding_and_threads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for directory in ("data", "models", "results"):
        Path(directory).mkdir()
    Path("data/manifest.json").write_bytes(b"[]")
    r = Recording.load(ROOT / "examples/hip/fit-sine.json")
    out = Path("models/motion.json")
    Model(Params()).export(out)
    details = dict(
        method="motion",
        fit=common.inventory([r]),
        host=common.platform_info(),
        prior_training="none",
        seed=common.SEED,
        within_budget=True,
        max_full_passes=common.BUDGET,
        max_cpu_seconds=common.CPU_LIMIT,
        max_rss_mib=common.MEM_LIMIT,
        cpu_s=1.0,
        process_peak_rss_mib=40,
        fit_mae_rad=0.01,
        passes=20,
        model_sha256=digest(out.read_bytes()),
    )
    details["host"]["thread_limits"] = dict.fromkeys(common.THREAD_KEYS, "1")
    common.dump("results/fit-motion.json", details)
    assert common.check_fit("motion", [r]) == details["model_sha256"]
    Model(Params(stall_nm=0.71)).export(out)
    with pytest.raises(ValueError, match="Stale"):
        common.check_fit("motion", [r])
    Model(Params()).export(out)
    details["host"]["thread_limits"]["OMP_NUM_THREADS"] = "2"
    common.dump("results/fit-motion.json", details)
    with pytest.raises(ValueError, match="budget"):
        common.check_fit("motion", [r])
