"""ST3025 reference methods, trained without any holdout or published fits."""

import argparse
import math
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from motion_id.fit import interval
from motion_id.records import digest
from motion_id.st3025.plant import Band

from ..common import Measure
from ..upgrade.study import read, save, threads
from .study import PLAN_SHA, Study, inventory, paths

CONTROLS = ("nominal", "sysid", "learned")
KT, R = 0.8825985, 2.7272727
STALL = 12 * KT / R
NOMINAL = np.array([1e-4, STALL * 0.166, KT**2 / R, 0.01, 0.01, STALL, 0.0])
BOUNDS = np.array(
    [
        (0.0001, 0.009),
        (0.32, 1.5),
        (0.135, 0.88),
        (0.0, 0.065),
        (0.0, 0.2),
        (1.7, 8.0),
        (0.0, 8.0),
    ]
)


def position(r):
    import mujoco as mj

    from ..mujoco_id import PositionServo

    class STServo(PositionServo):
        def __init__(self, record):
            super().__init__(record)
            self.m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
            self.original = self.goals.copy()
            self.clock = np.arange(len(self.goals))

        def run(self, params, *, individual=False):
            # The shared native PD model puts damping inside its force limit.
            # Support the full delay range before applying the held voltage scale.
            x = np.array(params, dtype=float, copy=True)
            self.goals = np.interp(self.clock - x[-1], self.clock, self.original)
            x[-1] = 0
            x[[1, 5]] *= self.r.rig.voltage_v / 12
            return super().run(x, individual=individual)

    return STServo(r)


def identify(train):
    from mujoco import sysid

    envs = [position(r) for r in train]
    low, high = BOUNDS.T
    params = sysid.ParameterDict()
    init = NOMINAL.copy()
    init[-1] = 1.0
    params.add(sysid.Parameter("servo", (init - low) / (high - low), np.zeros(7), np.ones(7)))
    history = []

    class Limit(Exception):
        pass

    def residual(x, _params):
        results = []
        for column in np.asarray(x).reshape(7, -1).T:
            if len(history) >= 512:
                raise Limit
            trial = low + column * (high - low)
            errors = [env.run(trial)[1:] - env.r.position[1:] for env in envs]
            history.append((float(np.mean([np.mean(abs(e)) for e in errors])), trial.copy()))
            results.append(
                np.concatenate(
                    [e / np.sqrt((np.hypot(e, 0.001) + 0.001) * len(e)) for e in errors]
                )
            )
            if len(history) % 50 == 0:
                print("SysID residual evaluations", len(history), flush=True)
        return [np.column_stack(results)], None, None

    try:
        sysid.optimize(
            params,
            residual,
            optimizer="mujoco",
            verbose=False,
            max_iters=22,
            x_scale="jac",
            eps=1e-5,
        )
    except Limit:
        pass
    finally:
        for env in envs:
            env.close()
    loss, best = min(history, key=lambda pair: pair[0])
    return dict(params=best.tolist(), passes=len(history), fit_mae_rad=loss)


class Inputs:
    """Provide gain/32, inertia*20 and gravity/2 to the shared history network."""

    def __init__(self, r):
        self.rig = SimpleNamespace(
            kp=r.rig.kp * 100 / 32, inertia=r.rig.inertia * 20 / 250, gravity=r.rig.gravity / 8
        )
        self.command, self.enabled, self.position = r.command, r.enabled, r.position

    def __len__(self):
        return len(self.command)


def predict(method, model, runs):
    if method == "learned":
        import torch

        from ..learned import predict as forward
        from ..learned import restore

        torch.set_num_threads(1)
        net = restore(model)
        return [forward(net, Inputs(r)) for r in runs]
    if method not in ("nominal", "sysid"):
        raise ValueError(method)
    results = []
    for r in runs:
        env = position(r)
        try:
            results.append(env.run(model["params"]))
        finally:
            env.close()
    return results


def run(study, root, method):
    path, report = paths(root, method)
    if path.exists() or report.exists():
        raise FileExistsError("Use an empty destination")
    limits = threads()
    train = study.development("fit") if method != "nominal" else []
    cal = study.development("calibration")
    if method == "learned":
        import torch

        from ..learned import train_network

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        version = str(torch.__version__)
    else:
        import mujoco

        version = mujoco.__version__
    with Measure() as clock:
        if method == "learned":
            data = train_network([Inputs(r) for r in train], 42)
        elif method == "sysid":
            data = identify(train)
        else:
            data = dict(params=NOMINAL.tolist(), passes=0)
        ys = predict(method, data, cal)
        band = interval([(y - r.position)[1:] for y, r in zip(ys, cal, strict=True)])
    save(path, data)
    receipt = dict(
        method=method,
        plan_sha256=PLAN_SHA,
        model_sha256=digest(path.read_bytes()),
        passes=data["passes"],
        calibration_passes=1,
        threads=limits,
        python=platform.python_version(),
        framework=version,
        prior_training="none",
        fit=inventory(train),
        calibration=inventory(cal),
        interval=band,
        seed=42,
        **clock.stats,
    )
    save(report, receipt)
    verify(root, method, inventory(train), inventory(cal))
    print(method, data["passes"], clock.stats, band, flush=True)


def verify(root, method, fit, cal):
    path, rep = paths(root, method)
    m, r = read(path), read(rep)
    b = r["interval"]
    if (
        r["method"] != method
        or r["plan_sha256"] != PLAN_SHA
        or r["threads"] != threads()
        or r["fit"] != (inventory([]) if method == "nominal" else fit)
        or r["prior_training"] != "none"
        or r["calibration"] != cal
        or r["calibration_passes"] != 1
        or not 0 < r["cpu_s"] <= 180
        or not 0 < r["process_peak_rss_mib"] <= 2048
        or not 0 < r["wall_s"] < math.inf
        or m["passes"] != r["passes"]
        # The history network scores the training set once after the optimizer.
        or not 0 <= r["passes"] + int(method == "learned") <= 1024
        or (method == "nominal" and (m["params"] != NOMINAL.tolist() or r["passes"] != 0))
        or (method == "learned" and (r["seed"] != 42 or r["passes"] != 160))
        or (method == "sysid" and not 1 <= r["passes"] <= 512)
        or b["trajectories"] != cal["runs"]
        or b["target"] != 0.9
        or b["radius_rad"] <= 0
        or digest(path.read_bytes()) != r["model_sha256"]
    ):
        raise ValueError("Mismatched reference trial")
    return m, Band(
        (b["radius_rad"], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0, 1.0, b["trajectories"], "constant"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("method", choices=CONTROLS)
    a = p.parse_args()
    run(Study(a.archive), a.root, a.method)
