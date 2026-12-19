import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from motion_id import Model, Params, Recording, Rig, fit, import_csv, replay, score
from motion_id.cli import main
from motion_id.fit import FastRollout, _fast_loss

HIP = Path(__file__).resolve().parents[1] / "examples" / "hip"


def lift():
    rig = Rig(**json.loads((HIP / "rig.json").read_text()))
    return import_csv(HIP / "lift.csv", rig, "lift_and_drop", "1")


def test_causality_and_enable():
    r = lift()
    assert len(r) == 1197 and np.count_nonzero(r.enabled) == 399
    assert r.rig.inertia == pytest.approx(0.07999 * 0.17**2 + 0.02136 * 0.15**2 / 3 + 3.77e-5)
    model = Model(Params())
    y = replay(model, r)
    # Poison every post-initial measurement and check the full rollout bitwise.
    labels = np.clip(-r.position, -3.0, 3.0)
    labels[0] = r.position[0]
    np.testing.assert_array_equal(y, replay(model, replace(r, position=labels)))
    goals = r.command.copy()
    goals[170:] = 0.5
    alt = replay(model, replace(r, command=goals))
    np.testing.assert_array_equal(y[:171], alt[:171])
    assert not np.allclose(y[171:300], alt[171:300])
    assert np.max(np.abs(y - replay(model, replace(r, enabled=np.ones(len(r)))))) > 0.5
    assert score(r, y)["n"] == len(r) - 1


def test_resampling_uses_past_inputs_only(tmp_path):
    p = tmp_path / "test.csv"
    p.write_text("time_s,command_rad,enabled,position_rad\n1,0,1,0\n1.006,1,0,1\n1.011,1,0,1\n")
    r = import_csv(p, lift().rig)
    assert list(r.command) == [0, 0, 1]
    assert list(r.enabled) == [True, True, False]
    assert r.position[1] == pytest.approx(5 / 6)
    for bad in ("1", "0.5", "1.0105", "nan"):
        p.write_text(f"time_s,command_rad,enabled,position_rad\n1,0,1,0\n{bad},1,1,1\n")
        with pytest.raises(ValueError):
            import_csv(p, r.rig)


def test_fit_export_cli(tmp_path):
    base = tmp_path / "lift.json"
    model_file = tmp_path / "model.json"
    main(["import", str(HIP / "lift.csv"), "--rig", str(HIP / "rig.json"), "-o", str(base)])
    main(
        [
            "fit",
            str(base),
            "--budget",
            "8",
            "--calibration",
            str(HIP / "calibration.json"),
            "-o",
            str(model_file),
        ]
    )
    model = Model.load(model_file)
    assert model.uncertainty["radius_rad"] > 0
    assert model.provenance["fit"][0]["samples"] == len(lift())
    with pytest.raises(ValueError, match="Duplicate"):
        fit([lift()], calibration=[lift()])
    exported = tmp_path / "exported.json"
    main(["export", str(model_file), "-o", str(exported)])
    assert exported.read_bytes() == model_file.read_bytes()
    path = tmp_path / "trace.csv"
    main(["replay", str(exported), str(HIP / "validation.json"), "--csv", str(path)])
    assert (
        len(path.read_text().splitlines()) == len(Recording.load(HIP / "validation.json")) + 1
    )
    obj = model.payload()
    obj["schema"] = "future"
    exported.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        Model.load(exported)


def test_reject_invalid_inputs():
    with pytest.raises(ValueError):
        replace(lift(), command=[np.nan, 0.0])
    with pytest.raises(ValueError):
        replace(lift(), enabled=[2] * len(lift()))
    with pytest.raises(ValueError):
        replace(lift().rig, arm_mass=-0.1)
    with pytest.raises(ValueError):
        Params(delay_s=0.006)


def test_c99_equivalence():
    import shutil
    import sys

    if not shutil.which("cc") or sys.platform not in ("linux", "darwin"):
        pytest.skip("optional C99 accelerator")
    runs = [lift(), Recording.load(HIP / "fit-sine.json")]
    p = Params(delay_s=0.0017, motor_friction=0.05, zero_rad=0.003, brake_ratio=1.3)
    errors = []
    for r in runs:
        y = replay(Model(p), r)
        np.testing.assert_allclose(FastRollout(r)(p), y, rtol=0, atol=1e-11)
        errors.append(score(r, y)["mae_rad"])
    assert _fast_loss(runs)(p) == pytest.approx(np.mean(errors), abs=1e-12)
    a = fit(runs, budget=32, fast=True)
    b = fit(runs, budget=32)
    assert a.params == b.params


def test_fit_limits_and_no_input_overwrite(tmp_path):
    source = tmp_path / "trajectory.json"
    r = lift()
    r.save(source)
    original = source.read_bytes()
    with pytest.raises(SystemExit):
        main(["fit", str(source), "-o", str(source)])
    assert source.read_bytes() == original
    servo = fit([r], budget=4)
    assert servo.outside_fit(r) == []
    changed = replace(r, rig=replace(r.rig, kp=120))
    assert servo.outside_fit(changed) == ["kp"]
    copy = servo.payload()
    copy["contract"]["dt_s"] = 1
    assert servo.payload()["contract"]["dt_s"] == 0.005


def test_cache_integrity_before_use(tmp_path, monkeypatch):
    import io

    from motion_id import dataset

    archive = tmp_path / "download.zip"
    monkeypatch.setattr(
        dataset.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"truncated")
    )
    with pytest.raises(ValueError, match="integrity"):
        dataset.fetch(archive)
    assert not archive.exists()
    archive.write_bytes(b"existing unrelated file")
    with pytest.raises(ValueError, match="Existing"):
        dataset.fetch(archive)
    assert archive.read_bytes() == b"existing unrelated file"
