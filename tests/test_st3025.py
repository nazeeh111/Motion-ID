"""Real development recordings and constructed edge cases for the ST3025 path."""

import csv
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from motion_id import st3025 as st
from motion_id.cli import main
from motion_id.st3025.fit import Simulations

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/st3025"
HAS_FAST = sys.platform in ("linux", "darwin") and shutil.which("cc") is not None


def load(name="validation-0"):
    return st.Recording.load(DATA / f"{name}.json")


def limited():
    return st.Model.load(ROOT / "models/st3025/limited.json")


def test_real_cli_fit_export_replay(tmp_path, capsys):
    out, again, trace = [tmp_path / k for k in ("m.json", "m2.json", "trace.csv")]
    train = sorted(DATA.glob("fit-*.json"))
    cal = sorted(DATA.glob("calibration-*.json"))

    def call(*args):
        main(["st3025", *map(str, args)])
        return capsys.readouterr().out

    result = json.loads(
        call(
            "fit",
            *train,
            "--calibration",
            *cal,
            "--variant",
            "limited",
            "--budget",
            20,
            "-o",
            out,
        )
    )
    assert result["fit_mae_rad"] > 0
    model = st.Model.load(out)
    assert model.band.calibration_runs == 2
    assert model.provenance["optimizer_passes"] == 19
    assert len(model.provenance["probe_sources"]) == 2
    call("export", out, "-o", again)
    assert out.read_bytes() == again.read_bytes()
    score = json.loads(call("replay", again, DATA / "validation-0.json", "--csv", trace))
    assert score["n"] == len(load()) - 1 and not score["used_for_fit_or_calibration"]
    assert score["interval_score_rad"] >= score["width_rad"] > 0
    with trace.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(load())
    assert rows[0]["prediction_rad"] == rows[0]["position_rad"]
    np.testing.assert_allclose(
        [float(x["prediction_rad"]) for x in rows], st.replay(model, load())
    )
    for args in (
        ("export", out, "-o", out),
        ("replay", again, DATA / "validation-0.json", "--csv", again),
        ("refit", out, "-o", again, "--csv", again),
        ("refit", out, "-o", out),
    ):
        with pytest.raises(SystemExit):
            call(*args)
    assert out.read_bytes() == again.read_bytes()


def test_resample(tmp_path):
    source = tmp_path / "run.csv"
    out = tmp_path / "run.json"
    header = "time_s,command_rad,enabled,position_rad\n"
    source.write_text(header + "2,0,0,0\n2.006,1,1,.3\n2.012,-1,0,.6\n")
    main(["st3025", "import", str(source), "--rig", str(DATA / "rig.json"), "-o", str(out)])
    r = st.Recording.load(out)
    assert r.first_s == 2
    np.testing.assert_allclose(r.position, [0, 0.25, 0.5])
    np.testing.assert_array_equal(r.command, [0, 0, 1])
    np.testing.assert_array_equal(r.enabled, [False, False, True])
    for bad in ("2.011,0,1,0", "2,0,1,0", "2.007,4,1,0", "2.006,1,2,0", "2.006,1,1,nan"):
        source.write_text(header + "2,0,0,0\n" + bad + "\n")
        with pytest.raises(ValueError):
            st.import_csv(source, r.rig)
    obj = r.payload()
    obj["dt_s"] = 0.01
    out.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        st.Recording.load(out)
    with pytest.raises(ValueError):
        st.import_raw(out)


def test_provenance_contract_and_causality(tmp_path):
    m, r = limited(), load()
    rejected = tmp_path / "bad.json"
    d = m.payload()
    changed = dict(d, contract={**d["contract"], "dt_s": 0.004})
    rejected.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        st.Model.load(rejected)
    with pytest.raises(ValueError):
        st.refit(m, rejected)
    with pytest.raises(ValueError, match="Duplicate"):
        st.fit([r], calibration=[replace(r, source_sha256="0" * 64)], budget=16)
    with pytest.raises(ValueError, match="high-travel"):
        st.fit([r], budget=16)
    y = st.replay(m, r)
    hidden = replace(r, position=np.r_[r.position[0], -r.position[1:]])
    np.testing.assert_array_equal(y, st.replay(m, hidden))
    assert len(y) == len(r)
    k = 520
    u = r.command.copy()
    u[k:] = np.where(u[k:] > 0, -1.0, 1.0)
    other = replace(hidden, command=u)
    altered = st.replay(m, other)
    np.testing.assert_array_equal(y[: k + 1], altered[: k + 1])
    np.testing.assert_array_equal(m.radii(r, y)[: k + 1], m.radii(other, altered)[: k + 1])
    assert np.max(abs(y - altered)) > 0.01
    with pytest.raises(ValueError):
        st.score(m, r, y[1:])


@pytest.mark.parametrize("delay", [0, 0.0123, 0.04])
def test_native_batch_state(delay):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    from motion_id.st3025.batch import Batch
    from motion_id.st3025.native import Native

    m = limited()
    m = replace(m, params=replace(m.params, delay_s=delay))
    r = load()
    other = load("fit-2")
    env = Native(m, r.rig)
    env.reset(r.position[0], r.command[0])
    batch = Batch(m, [r.rig, other.rig])
    batch.reset([r.position[0], other.position[0]], [r.command[0], other.command[0]])
    assert env.snapshot() == batch.snapshot()[0]
    with torch.no_grad():
        for k, ticks in enumerate((1, 4, 7, 1, 3, 2, 4)):
            u = float(r.command[20 * k])
            enable = k not in (1, 4)
            for _ in range(ticks):
                q = env.step(u, enable)
            if k % 2 and HAS_FAST:
                batch.hold_cpu(u, enable, ticks=ticks)
            else:
                for _ in range(ticks):
                    batch.step(u, enable)
            assert batch.q[0].item() == pytest.approx(q, abs=1e-12)
            assert batch.v[0].item() == pytest.approx(env.d.qvel[0], abs=1e-10)
            assert batch.radius[0].item() == pytest.approx(env.radius, abs=1e-12)
            snapshot = json.loads(json.dumps(batch.snapshot()))
            if k == 2:
                batch.reset(0, 0, ids=[1])
                assert batch.snapshot()[0] == snapshot[0]
                assert batch.snapshot()[1]["tick"] == 0
                batch.restore([snapshot[1]], ids=[1])
                assert batch.snapshot() == snapshot
            if k == 4:
                env.restore(snapshot[0])
                batch.restore([env.snapshot()], ids=[0])
    before = batch.snapshot()
    for bad in (
        dict(before[0], dt_s=0.01),
        dict(before[0], schema="old"),
        before[1],
        dict(before[0], tick=-1),
        dict(before[0], previous_goals_rad=[]),
    ):
        with pytest.raises(ValueError):
            batch.restore([bad], ids=[0])
        assert batch.snapshot() == before
    with pytest.raises(ValueError):
        batch.reset(1, 1, ids=[0, 0])
    env.m.opt.timestep = 0.006
    with pytest.raises(ValueError):
        env.step(0)
    if HAS_FAST:
        sims = Simulations([r, other], True)
        assert sims.evaluate(m.params) < 999
        for y, a in zip(sims.results(), [r, other], strict=True):
            np.testing.assert_allclose(y, st.replay(m, a), rtol=0, atol=1e-11)


def test_independent_aggregation_and_choice():
    pytest.importorskip("mujoco")
    from bench.waveshare.check_validation import average, direct, modes
    from bench.waveshare.comparison import measured, summarize
    from bench.waveshare.select import check_choice

    b = st.Band((0.1, 0, 0, 0, 0, 0, 0), 1.0, 1.0, 2, "constant")
    m = st.Model(st.Params(), b)
    pred = [np.array([0, 0, 0, 0, 0, 0.2]), np.r_[0.0, np.full(230, -0.1)]]

    def make(y):
        return replace(
            load(),
            position=np.zeros_like(y),
            command=np.zeros_like(y),
            enabled=np.r_[np.ones(len(y) - 2), 0, 1],
        )

    runs = [make(y) for y in pred]
    widths = [m.radii(r, y) for r, y in zip(runs, pred, strict=True)]
    rows = [measured(m, "bam-m3", r, y, w) for r, y, w in zip(runs, pred, widths, strict=True)]
    result = summarize([{"family": r.family} for r in runs], {"model": rows}, validation=True)[
        "all"
    ]["model"]
    physical = average([direct(r, y, w) for r, y, w in zip(runs, pred, widths, strict=True)])
    for k, v in physical.items():
        assert v == pytest.approx(result[k])
    assert result["gap"] == pytest.approx(0)
    assert result["abs_drift_rad"] == pytest.approx(0.15)
    by_mode = modes(runs, pred, widths)
    assert by_mode["all"]["coverage"] == pytest.approx(0.9)
    assert by_mode["disabled"]["coverage"] == pytest.approx(5 / 235)
    y = pred[1].copy()
    y[1:31] = 2.0
    for stat in (direct(runs[1], y, widths[1]), st.score(m, runs[1], y)):
        assert stat["final_second_mae_rad"] == pytest.approx(0.1)
        assert stat["mae_rad"] > 0.3
    d = json.loads((ROOT / "results/st3025/selection.json").read_bytes())
    assert check_choice(d, True) == "limited"
    with pytest.raises(ValueError, match="contradicts"):
        check_choice(dict(d, validation_choice="bam-m3"), True)
    with pytest.raises(ValueError, match="contradicts"):
        check_choice(d, False)
