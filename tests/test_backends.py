import json
from pathlib import Path

import numpy as np
import pytest

from motion_id import Model, Params, Recording, Rig, import_csv, replay

pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
from motion_id.batch import Batch  # noqa: E402
from motion_id.native import Native  # noqa: E402

HIP = Path(__file__).resolve().parents[1] / "examples" / "hip"


def test_native_batch_carry_reset_and_restore(tmp_path):
    rig = Rig(**json.loads((HIP / "rig.json").read_text()))
    a = import_csv(HIP / "lift.csv", rig)
    b = Recording.load(HIP / "fit-reversal.json")
    model = Model(
        Params(motor_friction=0.12, load_friction=0.2, zero_rad=0.006, brake_ratio=1.3)
    )
    path = tmp_path / "model.json"
    model.export(path)
    batch = Batch(Model.load(path), [a.rig, b.rig])
    sims = [Native(model, r.rig) for r in (a, b)]
    batch.reset([a.position[0], b.position[0]], [a.command[0], b.command[0]])
    for sim, r in zip(sims, (a, b), strict=True):
        sim.reset(r.position[0], r.command[0])
    assert [s.snapshot() for s in sims] == batch.snapshot()
    q, v = [], []
    for k in range(min(len(a), len(b)) - 1):
        if k == 171:
            # No episode boundary. Cross-restore the two representations.
            saved = json.loads(json.dumps(batch.snapshot()))
            batch.restore(json.loads(json.dumps([s.snapshot() for s in sims])))
            for sim, state in zip(sims, saved, strict=True):
                sim.restore(state)
        if k == 478:
            before = batch.snapshot()
            batch.reset(0.3, -0.1, 0.2, ids=[1])
            sims[1].reset(0.3, -0.1, 0.2)
            after = batch.snapshot()
            assert after[0] == before[0]
            assert after[1] == sims[1].snapshot()
        goals = [a.command[k], b.command[k]]
        flags = [bool(a.enabled[k]), bool(b.enabled[k])]
        q0 = [sim.step(u, on) for sim, u, on in zip(sims, goals, flags, strict=True)]
        q1 = batch.step(goals, flags)
        q.append(np.max(abs(np.asarray(q0) - q1.numpy())))
        v.append(np.max(abs([sim.d.qvel[0] for sim in sims] - batch.v.numpy())))
    assert max(q) < 1e-10 and max(v) < 1e-8
    assert batch.tick.tolist() == [s.tick for s in sims]
    with pytest.raises(ValueError):
        batch.restore([batch.snapshot()[1]], ids=[0])
    with pytest.raises(ValueError):
        batch.reset(0.0, 0.0, ids=[0, 0])
    with pytest.raises(ValueError):
        sims[0].restore({**sims[0].snapshot(), "dt_s": 0.001})
    for backend in ("mujoco", "torch"):
        np.testing.assert_allclose(
            replay(model, a, backend), replay(model, a), rtol=0, atol=1e-10
        )


def test_policy_gradient():
    r = Recording.load(HIP / "fit-sine.json")
    batch = Batch(Model(Params()), [r.rig] * 4)
    u = torch.full((4,), 0.05, dtype=torch.float64, requires_grad=True)
    batch.step(u).sum().backward()
    assert torch.isfinite(u.grad).all() and u.grad.min() > 0


def test_fused_hold_and_ownership():
    import shutil
    import sys

    if not shutil.which("cc") or sys.platform not in ("linux", "darwin"):
        pytest.skip("CPU accelerator requires C99")
    rig = Rig(**json.loads((HIP / "rig.json").read_text()))
    records = [import_csv(HIP / "lift.csv", rig), Recording.load(HIP / "fit-sine.json")]
    model = Model(Params(delay_s=0.0021, zero_rad=0.009, brake_ratio=1.25))
    direct = Batch(model, [r.rig for r in records])
    fused = Batch(model, [r.rig for r in records])
    for b in (direct, fused):
        b.reset([r.position[0] for r in records], [r.command[0] for r in records])
    with pytest.raises(RuntimeError):
        fused.hold_cpu([0.0, 0.0])
    with torch.no_grad():
        for k in range(0, 1100, 4):
            u = torch.tensor([float(r.command[k]) for r in records], dtype=torch.float64)
            flags = torch.tensor([bool(r.enabled[k]) for r in records])
            fused.hold_cpu(u, flags, ticks=4)
            for _ in range(4):
                direct.step_tensors(u, flags)
            u.fill_(0.0)
            torch.testing.assert_close(fused.q, direct.q, rtol=0, atol=1e-10)
            torch.testing.assert_close(fused.v, direct.v, rtol=0, atol=1e-8)
            torch.testing.assert_close(fused.previous, direct.previous, rtol=0, atol=0)
        assert fused.tick.tolist() == [1100, 1100]


@pytest.mark.parametrize("angle", [np.pi, -np.pi])
def test_float32_endpoint_snapshots(angle):
    r = Recording.load(HIP / "fit-sine.json")
    m = Model(Params())
    b = Batch(m, [r.rig], dtype=torch.float32)
    b.reset(0.0, angle)
    n = Native(m, r.rig)
    n.restore(json.loads(json.dumps(b.snapshot()[0])))
    assert n.previous == angle
    b.step(angle)
    n.restore(json.loads(json.dumps(b.snapshot()[0])))
    assert b.step(-angle).item() == pytest.approx(n.step(-angle), abs=1e-6)


def test_native_unapproved_time_step_stops_before_advance():
    r = Recording.load(HIP / "fit-sine.json")
    env = Native(Model(Params()), r.rig)
    before = env.snapshot()
    env.m.opt.timestep *= 2
    with pytest.raises(ValueError, match="timestep"):
        env.step(0.2, True)
    assert env.snapshot() == before
