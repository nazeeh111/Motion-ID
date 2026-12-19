"""Fit one contender in a fresh process. This entry point never opens a test recording."""

import argparse

from .common import (
    BUDGET,
    CPU_LIMIT,
    MEM_LIMIT,
    MODELS,
    RESULTS,
    SEED,
    THREAD_KEYS,
    Measure,
    bounded,
    dump,
    inventory,
    load,
    platform_info,
)


def train(method):
    from motion_id.records import digest

    if any(platform_info()["thread_limits"][k] != "1" for k in THREAD_KEYS):
        raise ValueError("Set all thread limits to 1 before starting Python")

    runs = load("fit")
    meta = dict(
        method=method,
        host=platform_info(),
        fit=inventory(runs),
        prior_training="none",
        seed=SEED,
        max_full_passes=BUDGET,
        max_cpu_seconds=CPU_LIMIT,
        max_rss_mib=MEM_LIMIT,
    )
    MODELS.mkdir(parents=True, exist_ok=True)
    if method == "sysid":
        import mujoco

        from .mujoco_id import identify

        meta["mujoco"] = mujoco.__version__
        with Measure() as t:
            out = identify(runs, ceiling=BUDGET)
        meta.update(passes=out["calls"], fit_mae_rad=out["fit_mae_rad"])
        dump(MODELS / "sysid.json", out)
    elif method in ("motion", "bam-m3"):
        from motion_id import fit

        with Measure() as t:
            model = fit(runs, budget=BUDGET, seed=SEED, fast=True, variant=method)
        meta.update(passes=BUDGET, fit_mae_rad=model.provenance["fit_mae_rad"])
        model.export(MODELS / f"{method}.json")
    elif method == "learned":
        import torch

        from .learned import train_network

        meta["torch"] = torch.__version__
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        meta["torch_threads"] = torch.get_num_threads()
        with Measure() as t:
            out = train_network(runs, SEED)
        meta.update(passes=out["passes"], fit_mae_rad=out["fit_mae_rad"])
        dump(MODELS / "learned.json", out)
    else:
        raise ValueError(method)
    meta.update(t.stats)
    meta["model_sha256"] = digest((MODELS / f"{method}.json").read_bytes())
    meta["within_budget"] = bounded(meta)
    dump(RESULTS / f"fit-{method}.json", meta)
    print(
        method, meta["passes"], meta["fit_mae_rad"], t.stats, meta["within_budget"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["sysid", "motion", "bam-m3", "learned"])
    train(p.parse_args().method)
