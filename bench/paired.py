"""Counterbalance execution order on one process with shared sampling noise."""

import itertools
import statistics

import numpy as np
import torch

from motion_id.records import digest

from .common import MODELS, RESULTS, Measure, dump, platform_info
from .policy import HOLD, UPDATES, WARMUP, H, N, experiment

METHODS = ("bam-fused", "bam-m3", "bam-upstream")


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trials = {name: experiment(name) for name in METHODS}
    samples = N * H * UPDATES
    stats = []
    max_trace = max_weights = 0.0
    # Same random stream for all three independent actors on every block.
    for update, _ in trials.values():
        torch.manual_seed(43)
        for i in range(WARMUP):
            update(i)
    for k, order in enumerate(list(itertools.permutations(METHODS)) * 2):
        rows = {}
        traces = []
        weights = []
        for name in order:
            torch.manual_seed(44 + k)
            update, actor = trials[name]
            with Measure() as m:
                trace = [update(WARMUP + k * UPDATES + i) for i in range(UPDATES)]
            traces.append(trace)
            weights.append(
                torch.cat([p.detach().flatten() for p in actor.parameters()]).numpy()
            )
            rows[name] = {
                "cpu_s": m.stats["cpu_s"],
                "wall_s": m.stats["wall_s"],
                "samples_cpu_s": samples / m.stats["cpu_s"],
                "samples_s": samples / m.stats["wall_s"],
            }
        max_trace = max(max_trace, float(np.ptp(traces, axis=0).max()))
        max_weights = max(max_weights, float(np.ptp(weights, axis=0).max()))
        stats.append({"order": order, "measures": rows})
        print(k, order, max_trace, max_weights, flush=True)
    if max(max_trace, max_weights) > 1e-7:
        raise ValueError("Divergent training paths")

    def describe(x):
        return dict(
            median=statistics.median(x),
            q25=float(np.quantile(x, 0.25)),
            q75=float(np.quantile(x, 0.75)),
        )

    comparisons = {}
    for name in METHODS[1:]:
        comparisons[name] = {}
        for key in ["cpu_s", "wall_s"]:
            ratios = [
                item["measures"][name][key] / item["measures"]["bam-fused"][key]
                for item in stats
            ]
            comparisons[name][key] = dict(
                **describe(ratios), faster_blocks=sum(x > 1 for x in ratios)
            )
    summary = {
        key: {name: describe([b["measures"][name][key] for b in stats]) for name in METHODS}
        for key in ("samples_s", "samples_cpu_s")
    }
    result = dict(
        model_sha256=digest((MODELS / "bam-m3.json").read_bytes()),
        host=platform_info(),
        torch=torch.__version__,
        blocks=stats,
        summary=summary,
        comparisons=comparisons,
        max_abs_update_trace_difference=max_trace,
        max_abs_parameter_difference=max_weights,
        envs=N,
        decisions_per_update=H,
        physics_ticks_per_decision=HOLD,
        updates_per_block=UPDATES,
        warmup_updates=WARMUP,
        samples_per_method=len(stats) * samples,
    )
    dump(RESULTS / "paired.json", result)
    print(comparisons, flush=True)


if __name__ == "__main__":
    run()
