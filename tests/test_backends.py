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
    for sim, r in zip(sims, (a, b), strict=False):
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
