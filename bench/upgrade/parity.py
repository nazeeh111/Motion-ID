"""Verify the deployed models in MuJoCo, PyTorch and the fused CPU backend."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motion_id import DT, Model
from motion_id.batch import Batch
from motion_id.native import Native
from motion_id.records import digest

from ..parity import inputs
from .design import AXES
from .evaluate import review_frozen
from .select import asset
from .study import Study, save, threads
from .train import paths

LIMITS = dict(q_rad=1e-9, v_rad_s=1e-7, radius_rad=1e-9)
IDS = [1, 3]


def observe(stats, name, refs, batch, active):
    result = stats.setdefault(name, dict.fromkeys(LIMITS, 0.0))
    q = np.array([refs[i].d.qpos[0] for i in active])
    v = np.array([refs[i].d.qvel[0] for i in active])
    half = np.array([refs[i].radius for i in active])
    if (batch.tick.numpy()[active] != [refs[i].tick for i in active]).any():
        raise AssertionError("Different clocks")
    if (batch.previous.numpy()[active] != [refs[i].previous for i in active]).any():
        raise AssertionError("Different delayed controls")
    for label, truth, test in (
        ("q_rad", q, batch.q),
        ("v_rad_s", v, batch.v),
        ("radius_rad", half, batch.radius),
    ):
        error = float(np.max(abs(truth - test.numpy()[active])))
        if not np.isfinite(error) or error > LIMITS[label]:
            raise AssertionError(f"{name} {label} error {error}")
        result[label] = max(result[label], error)


def round_trip(model, rigs, q0, u, flags, stats):
    batch = Batch(model, rigs[:5])
    batch.reset(q0[:5], u[0, :5])
    for i in range(311):
        batch.step_tensors(u[i, :5], flags[i, :5])
    initial = batch.snapshot()
    radius = batch.radius.clone()
    batch.reset([0.01, -0.02], [-0.4, 0.2], [0.4, -0.1], ids=IDS)
    changed = batch.snapshot()
    for i in (0, 2, 4):
        if changed[i] != initial[i] or radius[i] != batch.radius[i]:
            raise AssertionError("Reset changed an unrelated row")
    if model.adaptive and batch.radius[IDS].any():
        raise AssertionError("Stale uncertainty after reset")
    held = Batch(model, rigs[:5])
    held.restore(json.loads(json.dumps(initial)))
    held.restore([changed[i] for i in IDS], ids=IDS)
    if held.snapshot() != changed:
        raise AssertionError("Selective state restore lost history")
    native = [Native(model, r) for r in rigs[:5]]
    for axis, s in zip(native, held.snapshot(), strict=True):
        axis.restore(json.loads(json.dumps(s)))
    batch.restore([n.snapshot() for n in native])
    active = np.arange(5)
    observe(stats, "restored_eager", native, batch, active)
    observe(stats, "restored_fused", native, held, active)
    for k in range(311, 711, 4):
        goal, enabled = u[k, :5], flags[k, :5]
        # Include both sides of a scheduled disable/enable transition.
        if 431 <= k < 507:
            enabled = torch.zeros_like(enabled)
        held.hold_cpu(goal, enabled, ticks=4)
        for _ in range(4):
            batch.step_tensors(goal, enabled)
            for i, n in enumerate(native):
                n.step(goal[i].item(), enabled[i].item())
            observe(stats, "restored_eager", native, batch, active)
        observe(stats, "restored_fused", native, held, active)
    if held.tick.tolist() != [711, 400, 711, 400, 711]:
        raise AssertionError("Clock continuity failure")


@torch.no_grad()
def compare(model, runs):
    rigs = [r.rig for r in runs]
    refs = [Native(model, rig) for rig in rigs]
    for n, r in zip(refs, runs, strict=True):
        n.reset(r.position[0], r.command[0])
    u, flags, q0 = inputs(runs)
    eager = Batch(model, rigs)
    held = Batch(model, rigs)
    remaining = np.array([len(r) - 1 for r in runs])
    stats = {}
    ticks = 0
    for label, batch in (("eager", eager), ("fused", held)):
        batch.reset(q0, u[0])
        observe(stats, label, refs, batch, np.arange(len(refs)))
    for k in range(len(u) - 1):
        active = np.flatnonzero(remaining > k)
        for i in active:
            r = runs[i]
            refs[i].step(r.command[k], bool(r.enabled[k]))
        eager.step_tensors(u[k], flags[k])
        held.hold_cpu(u[k], flags[k])
        for label, batch in (("eager", eager), ("fused", held)):
            observe(stats, label, refs, batch, active)
        ticks += len(active)
    if ticks != remaining.sum():
        raise AssertionError("Missed samples")
    round_trip(model, rigs, q0, u, flags, stats)
    return dict(runs=len(runs), ticks=ticks, maxima=stats)


def run(study, root, *, development=False):
    threads()
    torch.set_num_threads(1)
    if not development:
        review_frozen(study, root)
    reports = {}
    for axis in AXES:
        path = paths(root, axis, "profiled")[0] if development else asset(root, axis)
        model = Model.load(path)
        runs = study.development(axis, "validation") if development else study.held_out(axis)
        reports[axis] = dict(model_sha256=digest(path.read_bytes()), **compare(model, runs))
        print(axis, reports[axis], flush=True)
    if not development:
        save(
            root / "results/v02/parity.json",
            dict(
                device="cpu",
                dtype="float64",
                dt_s=DT,
                tolerances=LIMITS,
                selective_reset_ids=IDS,
                pre_reset_ticks=311,
                post_reset_ticks=400,
                hold=4,
                outputs=reports,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--development", action="store_true")
    a = p.parse_args()
    run(Study(a.archive), a.destination, development=a.development)
