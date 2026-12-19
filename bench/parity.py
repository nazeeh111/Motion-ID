"""Run representation-level checks outside the accuracy experiment."""

import json

import numpy as np
import torch

from motion_id import DT, Model
from motion_id.batch import Batch
from motion_id.native import Native
from motion_id.records import digest

from .common import MODELS, RESULTS, TEST, dump, load
from .policy import HOLD, Upstream

Q_TOL, V_TOL = 1e-9, 1e-7


def maxima(errors, label, q, v):
    old = errors.setdefault(label, {"q_rad": 0.0, "v_rad_s": 0.0})
    if not np.isfinite(q) or not np.isfinite(v) or q > Q_TOL or v > V_TOL:
        raise AssertionError(f"{label} disagreement {q}, {v}")
    old["q_rad"] = max(old["q_rad"], float(q))
    old["v_rad_s"] = max(old["v_rad_s"], float(v))


def inputs(runs):
    n = max(map(len, runs))
    u = np.stack([np.pad(r.command, (0, n - len(r)), mode="edge") for r in runs], axis=1)
    flags = np.stack([np.pad(r.enabled, (0, n - len(r)), mode="edge") for r in runs], axis=1)
    return (
        torch.tensor(u),
        torch.tensor(flags),
        torch.tensor([float(r.position[0]) for r in runs], dtype=torch.float64),
    )


@torch.no_grad()
def parity():
    torch.set_num_threads(1)
    artifact = MODELS / "md300-hip.json"
    model = Model.load(artifact)
    runs = load(*TEST)
    rigs = [r.rig for r in runs]
    ctrl, flags, q0 = inputs(runs)
    native = [Native(model, r) for r in rigs]
    bat = Batch(model, rigs)
    fast = Batch(model, rigs)
    bat.reset(q0, ctrl[0])
    fast.reset(q0, ctrl[0])
    for i, n in enumerate(native):
        n.reset(q0[i], ctrl[0, i])
    if bat.snapshot() != [n.snapshot() for n in native] or fast.snapshot() != bat.snapshot():
        raise AssertionError("initial state mismatch")
    errors = {}
    remaining = np.array([len(r) - 1 for r in runs])
    steps = 0
    for k in range(len(ctrl) - 1):
        bat.step_tensors(ctrl[k], flags[k])
        fast.hold_cpu(ctrl[k], flags[k], 1)
        active = np.flatnonzero(remaining > k)
        u = ctrl[k].numpy()
        on = flags[k].numpy()
        angles = np.empty(len(active))
        vel = np.empty(len(active))
        for j, i in enumerate(active):
            angles[j] = native[i].step(u[i], on[i])
            vel[j] = native[i].d.qvel[0]
        for name, b in (("torch_native", bat), ("fused_native", fast)):
            maxima(
                errors,
                name,
                np.max(abs(b.q.numpy()[active] - angles)),
                np.max(abs(b.v.numpy()[active] - vel)),
            )
            if (
                not np.array_equal(b.previous.numpy()[active], u[active])
                or not (b.tick[active] == k + 1).all()
            ):
                raise AssertionError("tick or delay history mismatch")
        steps += len(active)
    if steps != remaining.sum():
        raise AssertionError("unscored data")
    # Independent reset and cross-device-agnostic serialization experiment.
    selected = [1, 3]
    b = Batch(model, rigs[:5])
    b.reset(q0[:5], ctrl[0, :5])
    for k in range(311):
        b.step_tensors(ctrl[k, :5], flags[k, :5])
    pre = b.snapshot()
    b.reset([0.01, 0.02], [-0.4, 0.2], [0.4, -0.1], ids=selected)
    fast = Batch(model, rigs[:5])
    fast.restore(json.loads(json.dumps(pre)))
    fast.restore([b.snapshot()[i] for i in selected], ids=selected)
    post = b.snapshot()
    if post != fast.snapshot() or any(post[i] != pre[i] for i in (0, 2, 4)):
        raise AssertionError("unselected rows changed")
    for n, s in zip(native[:5], post, strict=True):
        n.restore(json.loads(json.dumps(s)))
    b.restore([s.snapshot() for s in native[:5]])
    for k in range(311, 711):
        b.step_tensors(ctrl[k, :5], flags[k, :5])
        fast.hold_cpu(ctrl[k, :5], flags[k, :5])
        q = np.array([n.step(ctrl[k, i], flags[k, i].item()) for i, n in enumerate(native[:5])])
        v = np.array([n.d.qvel[0] for n in native[:5]])
        for name, batch in (("restored_native", b), ("restored_fused", fast)):
            maxima(
                errors, name, np.max(abs(batch.q.numpy() - q)), np.max(abs(batch.v.numpy() - v))
            )
    for batch in (b, fast):
        if batch.tick.tolist() != [711, 400, 711, 400, 711]:
            raise AssertionError("reset time mismatch")
    result = dict(
        device="cpu",
        dtype="float64",
        model_sha256=digest(artifact.read_bytes()),
        runs=len(runs),
        post_initial_ticks=steps,
        dt_s=DT,
        selective_reset_ids=selected,
        restored_steps_per_row=400,
        tolerances=dict(q_rad=Q_TOL, v_rad_s=V_TOL),
        maxima=errors,
    )
    dump(RESULTS / "parity.json", result)
    print(result, flush=True)


@torch.no_grad()
def policy_parity():
    """Compare the fitted eager, fused and independent BAM paths on common actions."""
    torch.set_num_threads(1)
    runs = load("fit")
    ctrl, _, q0 = inputs(runs)
    rigs = [r.rig for r in runs]
    on = torch.ones(len(rigs), dtype=torch.bool)
    errors = {}
    for name in ("bam-m3", "motion"):
        model = Model.load(MODELS / f"{name}.json")
        eager = Batch(model, rigs)
        fused = Batch(model, rigs)
        ref = Upstream(runs, model.params) if name == "bam-m3" else None
        for width in (1, HOLD):
            for env in (eager, fused, ref):
                if env is not None:
                    env.reset(q0, ctrl[0])
            for k in range(0, 1000, width):
                goal = ctrl[k]
                fused.hold_cpu(goal, on, width)
                for _ in range(width):
                    eager.step_tensors(goal, on)
                maxima(
                    errors,
                    f"{name}_hold{width}",
                    (eager.q - fused.q).abs().max().item(),
                    (eager.v - fused.v).abs().max().item(),
                )
                if not torch.equal(fused.previous, goal) or not (fused.tick == k + width).all():
                    raise AssertionError("incorrect CPU history")
                if ref and width == HOLD:
                    ref.advance(goal)
                    maxima(
                        errors,
                        "upstream_hold4",
                        (eager.q - ref.q).abs().max().item(),
                        (eager.v - ref.v).abs().max().item(),
                    )
                    if (
                        not np.array_equal(ref.previous, goal.numpy())
                        or abs(ref.sim.t - (k + width) * DT) > 1e-10
                    ):
                        raise AssertionError("upstream timestamp or goal mismatch")
    dump(
        RESULTS / "policy-parity.json",
        dict(
            maxima=errors,
            runs=len(runs),
            steps=1000,
            models={
                name: digest((MODELS / f"{name}.json").read_bytes())
                for name in ("bam-m3", "motion")
            },
        ),
    )
    print(errors, flush=True)


if __name__ == "__main__":
    policy_parity()
    parity()
