"""ST3025 state handoff, input delay, selective resets and agreement at every tick."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motion_id.records import DT, digest
from motion_id.st3025.batch import Batch
from motion_id.st3025.native import Native

from ..parity import inputs
from ..upgrade.study import save, threads
from .study import Study, paths, verify

LIMITS = dict(q_rad=1e-9, v_rad_s=1e-7, radius_rad=1e-9)
RESET = [0, 2]


def observe(stats, k, refs, active, b):
    keep = stats.setdefault(k, dict.fromkeys(LIMITS, 0.0))
    if not np.array_equal(b.tick.numpy()[active], [refs[i].tick for i in active]):
        raise ValueError("Different tick counters")
    if not np.array_equal(b.state.numpy()[active, 2:10], [refs[i].history for i in active]):
        raise ValueError("Different command history")
    if not np.array_equal(b.state.numpy()[active, 10], [refs[i].enabled for i in active]):
        raise ValueError("Different drive state")
    for name, source, target in (
        ("q_rad", [refs[i].d.qpos[0] for i in active], b.q),
        ("v_rad_s", [refs[i].d.qvel[0] for i in active], b.v),
        ("radius_rad", [refs[i].radius for i in active], b.radius),
    ):
        change = float(np.max(abs(target.numpy()[active] - source)))
        if not change <= LIMITS[name]:
            raise ValueError(f"{name} disagreement {change}")
        keep[name] = max(keep[name], change)


@torch.no_grad()
def compare(m, runs):
    u, on, q = inputs(runs)
    rigs = [r.rig for r in runs]
    refs = [Native(m, r) for r in rigs]
    for e, r in zip(refs, runs, strict=True):
        e.reset(r.position[0], r.command[0])
    eager, held = Batch(m, rigs), Batch(m, rigs)
    stats = {}
    for k, b in (("eager", eager), ("fused", held)):
        b.reset(q, u[0])
        observe(stats, k, refs, np.arange(len(runs)), b)
    n = np.array([len(r) - 1 for r in runs])
    ticks = 0
    for step in range(max(n)):
        active = np.flatnonzero(n > step)
        for i in active:
            r = runs[i]
            refs[i].step(r.command[step], bool(r.enabled[step]))
        eager.step(u[step], on[step])
        held.hold_cpu(u[step], on[step])
        observe(stats, "eager", refs, active, eager)
        observe(stats, "fused", refs, active, held)
        ticks += len(active)
    if ticks != int(n.sum()):
        raise AssertionError("Dropped measurements")

    # Separate episodic check. Never used for scoring accuracy.
    eager = Batch(m, rigs[:5])
    eager.reset(q[:5], u[0, :5])
    for i in range(301):
        eager.step(u[i, :5], on[i, :5])
    first = eager.snapshot()
    held = Batch(m, rigs[:5])
    held.restore(json.loads(json.dumps(first)))
    eager.reset([0.02, -0.03], [0.4, -0.2], [0.1, -0.05], ids=RESET)
    second = eager.snapshot()
    held.restore([second[i] for i in RESET], ids=RESET)
    if held.snapshot() != second or any(first[i] != second[i] for i in (1, 3, 4)):
        raise ValueError("Selective reset changed unaffected rows")
    refs = refs[:5]
    for i, e in enumerate(refs):
        e.restore(second[i])
    eager.restore([e.snapshot() for e in refs])
    active = np.arange(5)
    observe(stats, "restored_eager", refs, active, eager)
    observe(stats, "restored_fused", refs, active, held)
    for start in range(301, 701, 4):
        flags = on[start, :5] if not 381 <= start < 469 else torch.zeros(5, dtype=torch.bool)
        goal = u[start, :5]
        held.hold_cpu(goal, flags, 4)
        for _ in range(4):
            for i, e in enumerate(refs):
                e.step(goal[i].item(), flags[i].item())
            eager.step(goal, flags)
            observe(stats, "restored_eager", refs, active, eager)
        observe(stats, "restored_fused", refs, active, held)
    if held.tick.tolist() != [400, 701, 400, 701, 701]:
        raise ValueError("Wrong clocks after selective reset")
    return dict(runs=len(runs), ticks=ticks, maxima=stats)


def run(study, root, development):
    threads()
    torch.set_num_threads(1)
    runs = study.development("validation") if development else study.testing(root)
    reports = {}
    for method in ("bam-m3", "limited"):
        m, _ = verify(study, root, method)
        sha = digest(paths(root, method)[0].read_bytes())
        reports[method] = dict(model_sha256=sha, **compare(m, runs))
        print(method, reports[method], flush=True)
    if not development:
        save(
            root / "results/st3025/parity.json",
            dict(
                dt_s=DT,
                dtype="float64",
                device="cpu",
                selective_resets=RESET,
                tolerances=LIMITS,
                hold=4,
                models=reports,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--development", action="store_true")
    a = p.parse_args()
    run(Study(a.archive), a.root, a.development)
