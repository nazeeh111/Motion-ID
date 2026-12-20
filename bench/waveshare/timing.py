"""Timings for ST3025 policy training at the predeclared fixed workload."""

import argparse
import math
import platform
import statistics
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from motion_id.st3025.batch import Batch

from ..common import Measure, peak_mib
from ..policy import HOLD, UPDATES, WARMUP, H, N, training_loop
from ..upgrade.performance import ORDERS, describe, weights
from ..upgrade.study import save, threads
from .study import METHODS, PLAN_SHA, Study, verify

ARMS = (*METHODS, "point")
BLOCK = N * H * UPDATES


def trial(m, records):
    pool = [records[i % len(records)] for i in range(N)]
    env = Batch(m, [r.rig for r in pool])
    flags = torch.ones(N, dtype=torch.bool)

    def advance(goal):
        env.hold_cpu(goal, flags, HOLD)

    update, actor = training_loop(pool, env, env.reset, advance)
    return update, actor, env


def benchmark(study, root, isolated):
    limits = threads()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    forms = {k: verify(study, root, k) for k in METHODS}
    digests = {k: info["model_sha256"] for k, (_, info) in forms.items()}
    models = {k: m for k, (m, _) in forms.items()}
    models["point"] = replace(models["limited"], band=None)
    records = study.development("fit")
    arms = (isolated,) if isolated else ARMS
    orders = [[isolated]] * 5 if isolated else [[ARMS[x] for x in row] for row in ORDERS]
    suffix = "-" + isolated if isolated else ""
    dest = root / f"results/st3025/training{suffix}.json"
    if dest.exists():
        raise FileExistsError(dest)
    tests = {k: trial(models[k], records) for k in arms}
    initial = {}
    for k, (update, actor, _) in tests.items():
        torch.manual_seed(43)
        for i in range(WARMUP):
            update(i)
        initial[k] = weights(actor).copy()
    blocks = []
    error = 0.0
    for i, order in enumerate(orders):
        measurements = {}
        for k in order:
            update, actor, env = tests[k]
            torch.manual_seed(44 + i)
            with Measure() as meter:
                trace = [update(WARMUP + i * UPDATES + j) for j in range(UPDATES)]
            if not (env.tick == HOLD * H).all():
                raise ValueError("Wrong physics work")
            width = None
            if k != "point":
                if (
                    env.radius.shape != (N,)
                    or not torch.isfinite(env.radius).all()
                    or (env.radius <= 0).any()
                ):
                    raise ValueError("Missing interval")
                width = env.radius.mean().item()
            wall, cpu = meter.stats["wall_s"], meter.stats["cpu_s"]
            measurements[k] = dict(
                wall_s=wall,
                cpu_s=cpu,
                samples_s=BLOCK / wall,
                samples_cpu_s=BLOCK / cpu,
                trace=trace,
                end_mean_radius_rad=width,
            )
        if not isolated:
            x, y = (np.asarray(measurements[k]["trace"]) for k in ("point", "limited"))
            a, b = (weights(tests[k][1]) for k in ("point", "limited"))
            error = max(error, float(np.max(abs(x - y))), float(np.max(abs(a - b))))
        blocks.append(dict(order=order, measurements=measurements))
        print(i, *order, *[round(measurements[k]["samples_cpu_s"]) for k in order], flush=True)
    change = {k: float(np.linalg.norm(weights(tests[k][1]) - initial[k])) for k in arms}
    rates = {
        k: {
            label: describe([b["measurements"][k][label] for b in blocks])
            for label in ("samples_s", "samples_cpu_s")
        }
        for k in arms
    }
    ratios = {}
    if not isolated:
        for name in ("bam-m3", "weighted-m3", "point"):
            ratios[name] = {}
            for label in ("cpu_s", "wall_s"):
                times = [b["measurements"] for b in blocks]
                ratio = [t["limited"][label] / t[name][label] for t in times]
                ratios[name][label] = {
                    **describe(ratio),
                    "no_slower": sum(x <= 1 for x in ratio),
                }
    record = dict(
        arms=list(arms),
        models=digests,
        threads=limits,
        plan_sha256=PLAN_SHA,
        python=platform.python_version(),
        os=platform.system(),
        machine=platform.machine(),
        torch=str(torch.__version__),
        torch_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        warmup=WARMUP,
        envs=N,
        decisions=H,
        hold=HOLD,
        updates_per_block=UPDATES,
        samples_per_arm=len(blocks) * BLOCK,
        ticks_per_arm=len(blocks) * BLOCK * HOLD,
        blocks=blocks,
        rates=rates,
        limited_over=ratios,
        weight_change=change,
        max_same_dynamics_difference=error,
        peak_rss_mib=peak_mib(),
    )
    examine(record, digests, isolated)
    save(dest, record)
    print(ratios, record["peak_rss_mib"], flush=True)


def examine(r, digests, isolated=None):
    arms = [isolated] if isolated else list(ARMS)
    orders = [[isolated]] * 5 if isolated else [[ARMS[x] for x in row] for row in ORDERS]
    if (
        r["arms"] != arms
        or r["models"] != digests
        or r["threads"] != threads()
        or r["plan_sha256"] != PLAN_SHA
        or r["torch_threads"] != 1
        or r["interop_threads"] != 1
        or [r[x] for x in ("warmup", "envs", "decisions", "hold", "updates_per_block")]
        != [2, 128, 40, 4, 4]
        or r["samples_per_arm"] != len(orders) * 20480
        or r["ticks_per_arm"] != 4 * r["samples_per_arm"]
        or not 0 < r["peak_rss_mib"] <= 2048
        or not 0 <= r["max_same_dynamics_difference"] <= 1e-8
        or any(not 0 < r["weight_change"][k] < math.inf for k in arms)
    ):
        raise ValueError("Unmatched policy workload")
    for b, order in zip(r["blocks"], orders, strict=True):
        m = b["measurements"]
        if b["order"] != order or set(m) != set(order):
            raise ValueError("Incomplete or unbalanced block")
        for key in order:
            v = m[key]
            if (
                np.shape(v["trace"]) != (4, 2)
                or not np.isfinite(v["trace"]).all()
                or (key != "point" and not 0 < v["end_mean_radius_rad"] < math.inf)
                or (key == "point" and v["end_mean_radius_rad"] is not None)
            ):
                raise ValueError("Invalid training traces")
            for timer, rate in (("cpu_s", "samples_cpu_s"), ("wall_s", "samples_s")):
                if not 0 < v[timer] < math.inf or not math.isclose(
                    v[rate] * v[timer], BLOCK, rel_tol=1e-10
                ):
                    raise ValueError("Invalid rate")
        if not isolated:
            np.testing.assert_allclose(
                m["point"]["trace"], m["limited"]["trace"], rtol=0, atol=1e-8
            )
    for k in arms:
        for f in ("samples_s", "samples_cpu_s"):
            values = [b["measurements"][k][f] for b in r["blocks"]]
            if not math.isclose(
                statistics.median(values), r["rates"][k][f]["median"], rel_tol=1e-11
            ):
                raise ValueError("Invalid summary")
    if isolated:
        return None
    for name in ("bam-m3", "weighted-m3", "point"):
        for timer in ("cpu_s", "wall_s"):
            rows = [b["measurements"] for b in r["blocks"]]
            ratio = statistics.median(m["limited"][timer] / m[name][timer] for m in rows)
            if not math.isclose(ratio, r["limited_over"][name][timer]["median"], rel_tol=1e-11):
                raise ValueError("Invalid ratio")
    return r["limited_over"]["bam-m3"]["cpu_s"]["median"] <= 1.05


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--isolated", choices=METHODS)
    a = p.parse_args()
    benchmark(Study(a.archive), a.root, a.isolated)
