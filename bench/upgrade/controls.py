"""Secondary controls on the same mixed fit inputs as the primary comparison."""

import argparse
import platform
from pathlib import Path

import numpy as np

from motion_id import Model, fit, replay
from motion_id.records import digest

from ..common import Measure
from .design import AXES
from .study import PLAN_SHA, Study, read, save, threads
from .train import CPU_LIMIT, PASS_LIMIT, RSS_LIMIT, inputs, paths

TRAINED = ("sysid", "learned", "motion")
EXTRAS = ("nominal", *TRAINED)


def run(study, root, axis, method):
    limits = threads()
    mpath, rpath = paths(root, axis, method)
    if mpath.exists() or rpath.exists():
        raise FileExistsError("Choose a new destination")
    runs = study.development(axis, "fit")
    info = dict(
        axis=axis,
        method=method,
        plan_sha256=PLAN_SHA,
        fit=inputs(runs),
        threads=limits,
        prior_training="none",
        seed=42,
        python=platform.python_version(),
        platform=platform.system(),
        machine=platform.machine(),
        numpy=np.__version__,
        max_passes=PASS_LIMIT,
        max_cpu_s=CPU_LIMIT,
        max_rss_mib=RSS_LIMIT,
    )
    if method == "sysid":
        import mujoco

        from ..mujoco_id import identify

        info.update(mujoco=mujoco.__version__)
        with Measure() as timing:
            artifact = identify(runs, ceiling=PASS_LIMIT)
        passes = artifact["calls"]
        loss = artifact["fit_mae_rad"]
    elif method == "learned":
        import torch

        from ..learned import train_network

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        info.update(torch=str(torch.__version__), torch_threads=torch.get_num_threads())
        with Measure() as timing:
            artifact = train_network(runs, 42)
        passes = artifact["passes"]
        loss = artifact["fit_mae_rad"]
    elif method == "motion":
        with Measure() as timing:
            m = fit(runs, variant="motion", fast=True, budget=PASS_LIMIT, seed=42)
        artifact = m.payload()
        passes = m.provenance["budget"]
        loss = m.provenance["fit_mae_rad"]
    else:
        raise ValueError("Unknown baseline")
    info.update(passes=passes, fit_mae_rad=loss, **timing.stats)
    if not acceptable(info):
        raise ValueError(f"Fit outside declared limits {info}")
    save(mpath, artifact)
    info["model_sha256"] = digest(mpath.read_bytes())
    save(rpath, info)
    print(axis, method, passes, loss, timing.stats, flush=True)


def acceptable(info):
    return (
        info["threads"] == threads()
        and 0 < info["passes"] <= info["max_passes"] == PASS_LIMIT
        and 0 < info["cpu_s"] <= info["max_cpu_s"] == CPU_LIMIT
        and 0 < info["process_peak_rss_mib"] <= info["max_rss_mib"] == RSS_LIMIT
        and info.get("torch_threads", 1) == 1
        and info["prior_training"] == "none"
        and np.isfinite(info["fit_mae_rad"])
    )


def verify_extra(root, axis, method, signals):
    mpath, rpath = paths(root, axis, method)
    info = read(rpath)
    if (
        not acceptable(info)
        or info["method"] != method
        or info["axis"] != axis
        or info["plan_sha256"] != PLAN_SHA
        or info["fit"] != signals
        or info["model_sha256"] != digest(mpath.read_bytes())
    ):
        raise ValueError(f"Invalid secondary control {axis}/{method}")
    return info["model_sha256"]


def predict(root, axis, method, runs):
    mpath, _ = paths(root, axis, method)
    if method == "learned":
        import torch

        from ..learned import predict as forward
        from ..learned import restore

        torch.set_num_threads(1)
        network = restore(read(mpath))
        return [forward(network, r) for r in runs]
    if method == "motion":
        model = Model.load(mpath)
        return [replay(model, r) for r in runs]
    if method not in ("nominal", "sysid"):
        raise ValueError(method)
    from ..mujoco_id import NOMINAL, PositionServo

    params = NOMINAL if method == "nominal" else read(mpath)["params"]
    result = []
    for r in runs:
        env = PositionServo(r)
        try:
            result.append(env.run(params))
        finally:
            env.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("axis", choices=AXES)
    parser.add_argument("method", choices=TRAINED)
    args = parser.parse_args()
    run(Study(args.archive), args.destination, args.axis, args.method)
