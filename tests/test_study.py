"""Fault injection at the boundary between development and scoring."""

import copy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bench.upgrade import evaluate, extra_bands, freeze
from bench.upgrade.design import AXES, FRESH, TEST, verified_plan
from bench.upgrade.reference import THREADS
from bench.upgrade.select import choose
from bench.upgrade.study import PLAN_SHA, save
from motion_id.fit import interval
from motion_id.records import digest, encode


def test_fresh_assignment():
    rows = verified_plan()
    assert len({r["source"] for r in rows}) == 489
    test = [r for r in rows if r["axis"] in FRESH and r["role"] in TEST]
    assert len(test) == 169
    assert sum(r["role"] == "sweep" for r in test) == 47
    assert all(r["legacy"] in TEST for r in test)


@pytest.mark.parametrize("change", ["radius", "loss", "source", "model", "seal"])
def test_fail_before_holdout(tmp_path, monkeypatch, change):
    root = tmp_path
    chosen = dict(
        files={},
        bands={"profiled-fixed": {"radius_rad": 0.02}},
        scores={"matched": {"loss_rad": 0.03}},
    )
    data = {"outputs": {k: copy.deepcopy(chosen) for k in AXES}}
    selection = root / freeze.DECISION
    save(selection, data)
    for k in AXES:
        save(root / f"src/motion_id/assets/{k}.json", {"output": k})
    source = root / "metrics.py"
    source.write_text("threshold = 0.90\n")
    monkeypatch.setattr(freeze, "sources", lambda: ["metrics.py"])
    monkeypatch.setattr(freeze, "loaded", lambda name: root / name)
    monkeypatch.setattr(freeze, "upstream", lambda: {"bam": "fixed"})
    monkeypatch.setattr(freeze, "SEAL", root / "frozen.json")
    rev = "4" * 40
    save(freeze.SEAL, {"revision": rev, **freeze.snapshot(root)})
    pin = SimpleNamespace(REVISION=rev, SHA256=digest(freeze.SEAL.read_bytes()))
    monkeypatch.setitem(sys.modules, "bench.upgrade.pin", pin)
    freeze.check_seal(root)
    if change in ("radius", "loss"):
        if change == "radius":
            data["outputs"]["knee"]["bands"]["profiled-fixed"]["radius_rad"] *= 2
        else:
            data["outputs"]["hip"]["scores"]["matched"]["loss_rad"] += 0.001
        selection.write_bytes(encode(data))
    elif change == "source":
        source.write_text("threshold = 0.89\n")
    elif change == "model":
        (root / "src/motion_id/assets/side.json").write_text("{}")
    else:
        freeze.SEAL.write_text("{}")

    def forbidden(*a, **kw):
        pytest.fail("Reached the study before verifying the pre-test snapshot")

    monkeypatch.setattr(evaluate, "locked", forbidden)
    with pytest.raises(ValueError, match="pre-test"):
        evaluate.run(SimpleNamespace(held_out=forbidden), root)


def test_total_budget_includes_control_calibration(monkeypatch):
    for k in THREADS:
        monkeypatch.setenv(k, "1")
    ref = {"calibration": {"runs": 1, "signal_sha256": "x"}}
    fit = dict(cpu_s=179, wall_s=181, process_peak_rss_mib=100, model_sha256="weight")
    stage = dict(cpu_s=0.9, wall_s=2, process_peak_rss_mib=140)
    info = dict(
        measurement=stage,
        axis="side",
        method="learned",
        plan_sha256=PLAN_SHA,
        fit_sha256="report",
        model_sha256="weight",
        calibration=ref["calibration"],
        calibration_passes=1,
        combined=extra_bands.costs(stage, fit),
        threads=dict.fromkeys(THREADS, "1"),
        torch_threads=1,
        band=interval([np.array([0.02, 0.04])]),
    )
    args = ("side", "learned", ref, fit, "report")
    assert extra_bands.check(info, *args)["radius_rad"] == 0.04
    assert info["combined"] == dict(cpu_s=179.9, wall_s=183, peak_rss_mib=140)
    for delta in (
        {"calibration": {"runs": 1, "signal_sha256": "z"}},
        {"fit_sha256": "old"},
        {"calibration_passes": 2},
        {"torch_threads": 2},
    ):
        with pytest.raises(ValueError, match="over-budget"):
            extra_bands.check({**info, **delta}, *args)
    for delta in ({"cpu_s": 1.01}, {"process_peak_rss_mib": 2049}):
        larger = {**stage, **delta}
        bad = {**info, "measurement": larger, "combined": extra_bands.costs(larger, fit)}
        with pytest.raises(ValueError, match="over-budget"):
            extra_bands.check(bad, *args)


def test_runtime_and_validation_can_reject_profile():
    from bench.upgrade.select import RANKED

    reference = dict(
        all=dict(mae_rad=0.02, interval_score_rad=0.11),
        sweep=dict(abs_drift_rad=0.1, final_second_mae_rad=0.04),
        loss_rad=0.05,
    )
    scores = {name: copy.deepcopy(reference) for name in RANKED}
    p = scores["profiled"]
    p["sweep"] = dict(abs_drift_rad=0.05, final_second_mae_rad=0.035)
    p["loss_rad"] = 0.04
    assert choose(scores, False)[0] == "matched"
    assert choose(scores, True)[0] == "profiled"
    p["all"]["interval_score_rad"] = 0.111
    assert choose(scores, True)[0] == "matched"
