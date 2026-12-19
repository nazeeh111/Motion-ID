"""0.2 regression checks use the new development files, never blind scores."""

import csv
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from motion_id import Model, Params, Recording, SpeedResponse, fit, replay, score
from motion_id.cli import main
from motion_id.fit import FastRollout
from motion_id.intervals import ADAPTIVE, calibrate
from motion_id.model import drive
from motion_id.records import digest, encode

ROOT = Path(__file__).resolve().parents[1]
SIDE = ROOT / "examples/side"
FAST = shutil.which("cc") is not None and sys.platform in ("linux", "darwin")


def case(name):
    return Recording.load(SIDE / f"{name}.json")


def fixture_model():
    # Real data and a fixed curve exercise the interval estimator without a
    # numerical optimizer in tests that target serialization and replay.
    train = [case(f"fit-{s}") for s in ("heavy", "light", "ramp", "sine")]
    cal = [case("cal-sine"), case("cal-release")]
    m = Model(Params(), output="side", response=SpeedResponse(0.15, 0.10))
    band = calibrate(train, [replay(m, r) for r in train], cal, [replay(m, r) for r in cal])
    return replace(m, uncertainty=band)


def test_output_is_part_of_the_recording_and_model(tmp_path):
    side = case("fit-light")
    assert side.rig.output == "side"
    assert side.payload()["schema"] == "motion-id/recording/2"
    assert encode(side.payload()) == (SIDE / "fit-light.json").read_bytes()
    hip = Recording.load(ROOT / "examples/hip/chirp.json")
    assert hip.rig.output == "hip" and hip.payload()["schema"] == "motion-id/recording/1"
    original = ROOT / "models/md300-hip.json"
    assert (
        digest(original.read_bytes())
        == "b1a9d4f06cffc573cb324420c0eb643db74ce45d81c233ea8076b0d59e8b52de"
    )
    prior = Model.load(original)
    prior.export(tmp_path / "prior.json")
    assert original.read_bytes() == (tmp_path / "prior.json").read_bytes()
    assert score(hip, replay(prior, hip))["mae_rad"] == pytest.approx(0.0106530971347)
    with pytest.raises(ValueError, match="rig"):
        replay(prior, side)
    with pytest.raises(ValueError, match="mix"):
        fit([side], calibration=[hip], budget=2)
    with pytest.raises(ValueError, match="fast trajectories"):
        fit([case("fit-ramp")], variant="profiled", budget=256)


def test_velocity_ramp_and_drive_off():
    rig = case("fit-heavy").rig
    p = Params()
    curve = SpeedResponse(0.20, 0.10)
    for v, on in [(0, True), (3, True), (5, False), (-10, False)]:
        args = (p, rig, 0.3, v, 1.3, 1.3, on)
        assert drive(*args, curve) == drive(*args)
    assert drive(p, rig, 0.3, 8.0, 1.3, 1.3, True, curve) != drive(
        p, rig, 0.3, 8.0, 1.3, 1.3, True
    )
    with pytest.raises(ValueError):
        SpeedResponse(0.31, 0.1)
    with pytest.raises(ValueError):
        SpeedResponse(0.0, float("nan"))


def test_intervals_do_not_use_post_initial_data():
    m = fixture_model()
    r = case("cal-release")
    y = replay(m, r)
    radii = m.radii(r, y)
    assert radii[0] == 0.0 and m.uncertainty["method"] == ADAPTIVE
    assert np.all(radii[1:][~r.enabled[:-1]] == m.uncertainty["disabled_radius_rad"])
    assert np.ptp(radii[1:][r.enabled[:-1]]) > 0.001
    other = replace(r, position=np.r_[r.position[0], np.ones(len(r) - 1)])
    np.testing.assert_array_equal(y, replay(m, other))
    np.testing.assert_array_equal(radii, m.radii(other, y))
    goals = r.command.copy()
    goals[360:] = 0.6
    changed = replace(r, command=goals)
    z = replay(m, changed)
    np.testing.assert_array_equal(y[:361], z[:361])
    np.testing.assert_allclose(radii[:361], m.radii(changed, z)[:361], rtol=0, atol=1e-14)
    err = np.abs(y - r.position)[1:]
    s = score(r, y, m.uncertainty)
    assert s["width_rad"] == pytest.approx(2 * radii[1:].mean())
    assert s["interval_score_rad"] == pytest.approx(
        s["width_rad"] + 20 * np.maximum(0, err - radii[1:]).mean()
    )


def test_round_trip_and_fail_closed(tmp_path):
    m = fixture_model()
    path = tmp_path / "a.json"
    m.export(path)
    restored = Model.load(path)
    assert restored.payload() == m.payload()
    for field, value in (("speed_response", {}), ("schema", "motion-id/servo/1")):
        doc = restored.payload()
        doc[field] = value
        path.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            Model.load(path)
    doc = json.loads(json.dumps(m.payload()))
    doc["uncertainty"]["coefficients_rad"]["speed"] = -1
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        Model.load(path)


@pytest.mark.skipif(not FAST, reason="needs optional cc")
def test_auto_fits_a_profile_and_cli_traces_it(tmp_path, capsys):
    out = tmp_path / "model.json"
    main(
        [
            "fit",
            *map(str, sorted(SIDE.glob("fit-*.json"))),
            "--calibration",
            *map(str, sorted(SIDE.glob("cal-*.json"))),
            "--budget",
            "256",
            "--variant",
            "auto",
            "--fast",
            "-o",
            str(out),
        ]
    )
    capsys.readouterr()
    m = Model.load(out)
    assert m.response and m.adaptive
    assert (
        m.provenance["base_passes"]
        + m.provenance["profile_candidates"]
        + m.provenance["residual_passes"]
        == 256
    )
    r = case("fit-heavy")
    y = replay(m, r)
    np.testing.assert_allclose(y, FastRollout(r)(m.params, m.response), atol=1e-11, rtol=0)
    path = tmp_path / "trace.csv"
    main(["replay", str(out), str(SIDE / "fit-heavy.json"), "--csv", str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report["used_for_fit_or_calibration"]
    with path.open() as f:
        rows = list(csv.DictReader(f))
    width = np.array([float(x["upper_rad"]) - float(x["lower_rad"]) for x in rows])
    np.testing.assert_allclose(width, 2 * m.radii(r, y), atol=1e-13, rtol=0)
    assert report["width_rad"] == pytest.approx(width[1:].mean())


def test_fallback_for_a_missing_enable_mode():
    m = Model(Params(), output="side")
    a, b = case("fit-light"), case("cal-sine")
    band = calibrate([a], [replay(m, a)], [b], [replay(m, b)])
    assert band["pooled_fallback"] and band["disabled_ticks"] == 0
    assert band["disabled_radius_rad"] > 0


@pytest.mark.skipif(not FAST, reason="needs optional cc")
def test_band_history_native_held_and_eager():
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    from motion_id.batch import Batch
    from motion_id.native import Native

    m = fixture_model()
    r = case("fit-heavy")
    release = case("cal-release")
    sims = [Native(m, t.rig) for t in (r, release)]
    b = Batch(m, [r.rig, release.rig])
    c = Batch(m, b.rigs)
    assert not b.radius.any()
    for s, t in zip(sims, (r, release), strict=True):
        s.reset(t.position[0], t.command[0])
    states = [n.snapshot() for n in sims]
    b.restore(states)
    c.restore(states)
    with torch.no_grad():
        for k in range(0, 900, 4):
            u = torch.tensor([r.command[k], release.command[k]], dtype=torch.float64)
            flags = torch.tensor([bool(r.enabled[k]), bool(release.enabled[k])])
            c.hold_cpu(u, flags, 4)
            for _ in range(4):
                b.step_tensors(u, flags)
                for i, n in enumerate(sims):
                    n.step(u[i], flags[i].item())
            for batch in (b, c):
                np.testing.assert_allclose(
                    batch.radius.numpy(), [n.radius for n in sims], atol=1e-11, rtol=0
                )
                np.testing.assert_allclose(
                    batch.q.numpy(), [n.d.qpos[0] for n in sims], atol=1e-11, rtol=0
                )
            u.fill_(0.4)
            if k == 448:
                old = b.snapshot()
                c.restore(json.loads(json.dumps(old)))
                sims[0].restore(c.snapshot()[0])
                assert old == c.snapshot()
        old = c.snapshot()
        before = c.radius.clone()
        c.reset(0.0, 0.2, ids=[1])
        assert old[0] == c.snapshot()[0] and before[0] == c.radius[0] and c.radius[1] == 0
        c.restore([old[1]], ids=[1])
        assert c.snapshot() == old
        for delta in (
            {"last_enabled": 1},
            {"speed_change_ema": -1.0},
            {"schema": "motion-id/state/1"},
        ):
            with pytest.raises(ValueError):
                c.restore([{**old[0], **delta}], ids=[0])
            assert c.snapshot() == old
        with pytest.raises(ValueError):
            c.hold_cpu([0.3, 4.0])
        assert c.snapshot() == old
        with pytest.raises(ValueError):
            Native(replace(m, response=SpeedResponse(0.10, 0.10)), r.rig).restore(old[0])


def test_native_interval_matches_complete_replay():
    pytest.importorskip("mujoco")
    from motion_id.native import Native

    m = fixture_model()
    for k in ("fit-heavy", "cal-release"):
        r = case(k)
        y = replay(m, r)
        n = Native(m, r.rig)
        n.reset(r.position[0], r.command[0])
        radii = [n.radius]
        for u, f in zip(r.command[:-1], r.enabled[:-1], strict=True):
            n.step(float(u), bool(f))
            radii.append(n.radius)
        np.testing.assert_allclose(radii, m.radii(r, y), rtol=0, atol=1e-10)


def test_fixed_interval_identity_and_legacy_key():
    from motion_id.fit import interval
    from motion_id.model import State, pack_state, unpack_state

    r = case("fit-light")
    band = interval([np.array([0.03])])
    m = Model(Params(), uncertainty=band, output="side")
    state = pack_state(m, r.rig, State(0.1, 0.2, 0.3, 4))
    for other in (
        replace(m, uncertainty={**band, "radius_rad": 0.04}),
        replace(m, uncertainty=None),
    ):
        with pytest.raises(ValueError, match="Incompatible"):
            unpack_state(other, r.rig, state)
    prior = Model.load(ROOT / "models/md300-hip.json")
    hip = Recording.load(ROOT / "examples/hip/drop.json")
    old = replace(prior, uncertainty=None)
    assert old.key(hip.rig) == prior.key(hip.rig)


@pytest.mark.skipif(not FAST, reason="needs optional cc")
def test_fused_strided_and_broadcast_buffers():
    torch = pytest.importorskip("torch")
    from motion_id.batch import Batch

    r = case("fit-light")
    m = fixture_model()
    rigs = [r.rig] * 3
    eager, held = Batch(m, rigs), Batch(m, rigs)
    both = (eager, held)
    for b in both:
        b.reset(r.position[0], r.command[0])
    u = torch.tensor(r.command[:6].copy(), dtype=torch.float64)[::2]
    flags = torch.tensor([True, False, False, True, True, True])[::2]
    assert not u.is_contiguous() and not flags.is_contiguous()
    before = u.clone()
    with torch.no_grad():
        for goal, on in ((u, flags), (0.02, True), (-0.34, False), (u, True)):
            held.hold_cpu(goal, on, ticks=7)
            for _ in range(7):
                eager.step(goal, on)
            for k in ("q", "v", "previous", "radius", "tick"):
                torch.testing.assert_close(
                    getattr(eager, k), getattr(held, k), atol=1e-12, rtol=0
                )
        torch.testing.assert_close(u, before, atol=0, rtol=0)
        snap = held.snapshot()
        u.fill_(0.5)
        for bad in (float("nan"), float("inf"), 3.2, -4.0):
            with pytest.raises(ValueError):
                held.hold_cpu([0.3, bad, 0.2])
            assert snap == held.snapshot()
        with pytest.raises(ValueError, match="boolean"):
            held.hold_cpu(0.0, [0, 1, 1])
        assert snap == held.snapshot()
