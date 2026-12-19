"""Measured CPU training with the v0.1.0 kernel and two same-dynamics controls."""

import argparse
import importlib.util
import json
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from motion_id.batch import Batch
from motion_id.records import digest

from ..common import Measure, peak_mib
from ..policy import HOLD, UPDATES, WARMUP, H, N, training_loop
from .design import AXES
from .evidence import runtime_digest
from .study import Study, save, threads
from .train import verify

OLD_TREE = "2048d99787d44f6ec6300a647759bc8fca6f97042c56bcd52ca88cf69da556cb"
ARMS = ("v01", "matched", "point", "profiled")
# Balanced Latin square, including first-order carryover, repeated six times.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)) * 6
MARGIN = 1.05


def old_library(checkout):
    """Load the tagged CPU implementation, using its own relative imports."""
    pkg = checkout / "src" / "motion_id"
    fingerprint = {
        p.name: digest(p.read_bytes()) for p in pkg.iterdir() if p.suffix in (".py", ".c")
    }
    if digest(json.dumps(fingerprint, sort_keys=True).encode()) != OLD_TREE:
        raise ValueError("Use a clean Motion ID v0.1.0 checkout")
    name = "_motion_id_v01"
    spec = importlib.util.spec_from_file_location(name, pkg / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    batch = importlib.import_module(name + ".batch").Batch
    if package.__version__ != "0.1.0":
        raise ValueError("Wrong reference version")
    return package, batch


def rig01(lib, r):
    geometry = r.rig.payload()
    geometry.pop("output", None)
    return lib.Rig(**geometry)


def trial(arm, models, train, old):
    records = [train[i % len(train)] for i in range(N)]
    expected = models["matched"] if arm in ("matched", "v01") else models["profiled"]
    if arm == "v01":
        lib, batch = old
        env = batch(
            lib.Model(lib.Params(**asdict(expected.params))), [rig01(lib, r) for r in records]
        )
    else:
        model = replace(expected, uncertainty=None) if arm == "point" else expected
        env = Batch(model, [r.rig for r in records])
    flags = torch.ones(N, dtype=torch.bool)

    def advance(goal):
        env.hold_cpu(goal, flags, ticks=HOLD)

    update, actor = training_loop(records, env, env.reset, advance)
    return update, actor, env


def weights(actor):
    return torch.cat([p.detach().flatten() for p in actor.parameters()]).numpy()


def describe(values):
    low, median, high = np.quantile(values, [0.25, 0.5, 0.75])
    return dict(median=float(median), q25=float(low), q75=float(high))


def measured(tests, orders):
    before = {}
    for name, (update, actor, _env) in tests.items():
        torch.manual_seed(43)
        for i in range(WARMUP):
            update(i)
        before[name] = weights(actor)
    blocks = []
    n = N * H * UPDATES
    discrepancy = 0.0
    for i, order in enumerate(orders):
        measurements = {}
        for name in order:
            torch.manual_seed(44 + i)
            update, actor, env = tests[name]
            with Measure() as m:
                trace = [update(WARMUP + i * UPDATES + k) for k in range(UPDATES)]
            # Kernels maintain the interval on each hold, even though the policy
            # has the same four inputs in every arm. Never feed width to the actor.
            if not (env.tick == HOLD * H).all():
                raise ValueError("Missing physics work")
            if name in ("profiled", "matched"):
                r = env.radius
                if r.shape != (N,) or not torch.isfinite(r).all() or (r < 0).any():
                    raise ValueError("Missing intervals")
            wall = m.stats["wall_s"]
            cpu = m.stats["cpu_s"]
            measurements[name] = dict(
                wall_s=wall,
                cpu_s=cpu,
                samples_s=n / wall,
                samples_cpu_s=n / cpu,
                trace=trace,
                end_radius_mean_rad=float(env.radius.mean())
                if name in ("profiled", "matched")
                else None,
            )
        for a, b in (("v01", "matched"), ("point", "profiled")):
            if a in tests and b in tests:
                disparity = np.max(
                    np.abs(
                        np.asarray(measurements[a]["trace"])
                        - np.asarray(measurements[b]["trace"])
                    )
                )
                weight_change = np.max(np.abs(weights(tests[a][1]) - weights(tests[b][1])))
                discrepancy = max(discrepancy, float(disparity), float(weight_change))
        blocks.append(dict(order=order, measurements=measurements))
        print(
            i,
            *order,
            "CPU samples/s",
            *[round(measurements[k]["samples_cpu_s"]) for k in order],
            flush=True,
        )
    changes = {
        k: float(np.linalg.norm(weights(actor) - before[k]))
        for k, (_, actor, _) in tests.items()
    }
    if discrepancy > 1e-8 or any(not np.isfinite(x) or x <= 0 for x in changes.values()):
        raise ValueError("Check parity and actual policy updates")
    rates = {
        k: {
            f: describe([r["measurements"][k][f] for r in blocks])
            for f in ("samples_s", "samples_cpu_s")
        }
        for k in tests
    }
    ratios = {}
    for name in tests:
        if name == "profiled" or "profiled" not in tests:
            continue
        ratios[name] = {}
        for f in ("cpu_s", "wall_s"):
            ratio = [
                r["measurements"]["profiled"][f] / r["measurements"][name][f] for r in blocks
            ]
            ratios[name][f] = dict(
                **describe(ratio), no_slower_blocks=sum(x <= 1.0 for x in ratio)
            )
    return dict(
        blocks=blocks,
        rates=rates,
        profiled_time_over=ratios,
        within_paired_margin=(
            ratios["v01"]["cpu_s"]["median"] <= MARGIN if "v01" in ratios else None
        ),
        peak_rss_mib=peak_mib(),
        delta_l2=changes,
        max_same_dynamics_difference=discrepancy,
        samples_per_arm=n * len(blocks),
        ticks_per_arm=n * len(blocks) * HOLD,
    )


def benchmark(study, root, old_checkout, axis, isolated=None):
    limits = threads()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    arms = (isolated,) if isolated else ARMS
    suffix = f"-{isolated}" if isolated else ""
    out = root / "results" / "v02" / f"training-{axis}{suffix}.json"
    if out.exists():
        raise FileExistsError(out)
    old = old_library(old_checkout) if "v01" in arms else None
    pairs = {arm: verify(study, root, axis, arm) for arm in ("profiled", "matched")}
    models = {key: value[0] for key, value in pairs.items()}
    runs = study.development(axis, "fit")
    tests = {k: trial(k, models, runs, old) for k in arms}
    orders = (
        [[isolated] for _ in range(5)]
        if isolated
        else [[ARMS[i] for i in order] for order in ORDERS]
    )
    stats = measured(tests, orders)
    report = dict(
        axis=axis,
        arms=list(arms),
        reference_tree=OLD_TREE,
        runtime_sha256=runtime_digest(),
        models={key: value[1]["model_sha256"] for key, value in pairs.items()},
        threads=limits,
        torch_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        python=platform.python_version(),
        os=platform.system(),
        arch=platform.machine(),
        torch=str(torch.__version__),
        cpu_ratio_ceiling=MARGIN,
        warmup_updates=WARMUP,
        envs=N,
        decisions=H,
        ticks_per_decision=HOLD,
        updates_per_block=UPDATES,
        **stats,
    )
    if report["peak_rss_mib"] > 2048:
        raise RuntimeError("RSS budget exceeded")
    save(out, report)
    print(report["profiled_time_over"], "RSS", stats["peak_rss_mib"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("v01_checkout", type=Path)
    p.add_argument("axis", choices=AXES)
    p.add_argument("--isolated", choices=ARMS)
    a = p.parse_args()
    benchmark(Study(a.archive), a.destination, a.v01_checkout, a.axis, a.isolated)
