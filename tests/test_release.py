"""Exercise the offline wheel example and its correspondence to raw held-out rows."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from motion_id import DT, Model, refit, replay
from motion_id.cli import main
from motion_id.records import digest
from motion_id.release import RETAINED, example

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("axis", ["side", "knee", "hip"])
def test_packaged_models_and_demo(axis, tmp_path, capsys):
    model, recording = example(axis)
    assert model.provenance["chosen_method"] == RETAINED[axis]
    assert recording.source_sha256 not in model.provenance["raw_members"]
    assert recording.source_sha256 not in model.provenance["validation_source_ids"]
    manifest = json.loads((ROOT / "bench/upgrade/plan.json").read_bytes())
    (row,) = [r for r in manifest if r["source"] == recording.source_sha256]
    assert (row["axis"], row["role"], row["rank"], row["kp"]) == (axis, "sweep", 7, 40)
    results = ROOT / "results/v02"
    decision = json.loads((results / "deployment.json").read_bytes())["outputs"][axis]
    out = tmp_path / f"{axis}.json"
    model.export(out)
    assert digest(out.read_bytes()) == decision["model_sha256"]
    y = replay(Model.load(out), recording)
    w = model.radii(recording, y)
    if model.adaptive:
        assert w[0] == 0 and np.ptp(w) > 0
    else:
        assert w[0] > 0 and np.ptp(w) == 0
    table = tmp_path / "trace.csv"
    main(["demo", axis, "--csv", str(table)])
    report = json.loads(capsys.readouterr().out)
    assert report["used_for_fit_or_calibration"] is False
    assert report["source_sha256"] == recording.source_sha256
    with table.open(newline="") as f:
        trace = list(csv.DictReader(f))
    assert len(trace) == len(recording)
    for k, v in (
        ("time_s", np.arange(len(y)) * DT),
        ("command_rad", recording.command),
        ("position_rad", recording.position),
        ("prediction_rad", y),
        ("lower_rad", y - w),
        ("upper_rad", y + w),
    ):
        np.testing.assert_allclose([float(t[k]) for t in trace], v, rtol=0, atol=1e-11)
    with (results / "trajectories.csv").open(newline="") as f:
        (match,) = [
            r
            for r in csv.DictReader(f)
            if r["method"] == decision["selected"] and r["source"] == row["source"]
        ]
    for k in (
        "mae_rad",
        "abs_drift_rad",
        "final_second_mae_rad",
        "coverage",
        "width_rad",
        "interval_score_rad",
    ):
        assert report[k] == pytest.approx(float(match[k]), abs=1e-10)


def test_demo_rejects_mismatched_data_and_colliding_paths(tmp_path):
    with pytest.raises(ValueError):
        example("wrong")
    m, _ = example("knee")
    p = tmp_path / "corrupt.zip"
    p.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="archive"):
        refit(m, p, fast=True)
    with pytest.raises(SystemExit):
        main(["refit", "knee", str(p), "-o", str(p)])
    assert p.read_bytes() == b"unexpected"
