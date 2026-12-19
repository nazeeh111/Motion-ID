"""Nominal and identified MuJoCo position servo with native friction."""

from __future__ import annotations

import math
import time

import mujoco as mj
import numpy as np
from mujoco.rollout import Rollout

from motion_id import DT
from motion_id.native import pendulum_xml

# Rotor inertia, torque per kp/radian, D gain, passive damping, Coulomb torque,
# drive limit and transport lag in fractions of one control interval.
NOMINAL = np.array(
    [
        3e-4,
        (12 * 0.68 / 11) * 0.001 * 180 / math.pi,
        (12 * 0.68 / 11) * 0.01148,
        0.68 * 0.6 / 11,
        0.01,
        0.99 * 12 * 0.68 / 11,
        0.0,
    ]
)
LIMITS = np.array(
    [
        (1.2e-4, 0.0018),
        (0.012, 0.12),
        (0, 0.04),
        (0.005, 0.16),
        (0, 0.12),
        (0.31, 1.34),
        (0.0, 1.0),
    ]
)


class PositionServo:
    """One native joint and a limited PD actuator. Off intervals keep braking."""

    def __init__(self, r):
        self.r = r
        xml = pendulum_xml(
            r.rig,
            NOMINAL[0],
            actuator='<position joint="shaft" kp="1" kv=".01" forcerange="-1 1"/>',
            joint_attributes='frictionloss=".01" damping=".03"',
        )
        self.m = mj.MjModel.from_xml_string(xml)
        self.m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_WARMSTART.value
        self.d = mj.MjData(self.m)
        self.initial = np.array([[0.0, r.position[0], 0.0]])
        size = mj.mj_stateSize(self.m, mj.mjtState.mjSTATE_FULLPHYSICS)
        if size != 3:
            raise ValueError("Unexpected MuJoCo integration state")
        self.goals = r.command[:-1].copy()
        self.prev = np.r_[self.goals[0], self.goals[:-1]]
        self.starts = np.r_[0, np.flatnonzero(np.diff(r.enabled[:-1])) + 1]
        self.ends = np.r_[self.starts[1:], len(self.goals)]
        self.pool = Rollout(nthread=0)

    def configure(self, x):
        self.m.dof_armature[0] = x[0] - 1e-8
        self.m.dof_damping[0] = x[3]
        self.m.dof_frictionloss[0] = x[4]
        self.m.actuator_forcerange[0] = -x[5], x[5]
        mj.mj_setConst(self.m, self.d)

    def gains(self, x, enabled):
        kp = x[1] * self.r.rig.kp if enabled else 0.0
        self.m.actuator_gainprm[0, 0] = kp
        self.m.actuator_biasprm[0, 1] = -kp
        self.m.actuator_biasprm[0, 2] = -x[2] if enabled else 0.0

    def run(self, x, *, individual=False):
        self.configure(x)
        u = (1 - x[-1]) * self.goals + x[-1] * self.prev
        y = np.empty(len(self.r))
        y[0] = self.initial[0, 1]
        if individual:
            mj.mj_resetData(self.m, self.d)
            self.d.qpos[0] = y[0]
            for i, goal in enumerate(u):
                self.gains(x, self.r.enabled[i])
                self.d.ctrl[0] = goal
                mj.mj_step(self.m, self.d)
                y[i + 1] = self.d.qpos[0]
            return y
        state = self.initial
        for start, end in zip(self.starts, self.ends, strict=True):
            self.gains(x, self.r.enabled[start])
            states, _ = self.pool.rollout(self.m, self.d, state, u[start:end].reshape(1, -1, 1))
            y[start + 1 : end + 1] = states[0, :, 1]
            # Carry time, velocity and angle over every change of drive mode.
            state = states[:, -1, :].copy()
            if abs(state[0, 0] - end * DT) > 1e-9:
                raise FloatingPointError("Native trajectory did not reach the expected time")
        return y

    def close(self):
        self.pool.close()


def identify(records, *, max_iters=22, ceiling=1024):
    """Call the official MuJoCo SysID optimizer on native free-run residuals."""
    from mujoco import sysid

    if not hasattr(sysid, "optimize"):
        raise RuntimeError("Install mujoco[sysid]==4.0.1")
    solvers = [PositionServo(r) for r in records]
    lo, hi = LIMITS.T
    start = NOMINAL.copy()
    start[-1] = 0.5
    initial = sysid.ParameterDict()
    initial.add(sysid.Parameter("scaled", (start - lo) / (hi - lo), np.zeros(7), np.ones(7)))
    calls = 0
    history = []
    start_clock = time.process_time()

    def residual(x, _params):
        nonlocal calls
        out = []
        for column in np.asarray(x).reshape(7, -1).T:
            if calls >= ceiling:
                raise RuntimeError("SysID exceeded budget")
            trial = lo + column * (hi - lo)
            errors = [s.run(trial)[1:] - s.r.position[1:] for s in solvers]
            history.append((float(np.mean([np.mean(abs(e)) for e in errors])), trial.copy()))
            # Smooth L1 residual for the least-squares solver, equal weight per run.
            out.append(
                np.concatenate(
                    [e / np.sqrt((np.hypot(e, 0.001) + 0.001) * len(e)) for e in errors]
                )
            )
            calls += 1
            if calls % 50 == 0:
                print(
                    f"SysID {calls} calls, {time.process_time() - start_clock:.2f} CPU seconds",
                    flush=True,
                )
        return [np.column_stack(out)], None, None

    try:
        sysid.optimize(
            initial,
            residual,
            optimizer="mujoco",
            verbose=False,
            max_iters=max_iters,
            x_scale="jac",
            eps=1e-5,
        )
    finally:
        for s in solvers:
            s.close()
    loss, x = min(history, key=lambda pair: pair[0])
    return dict(params=x.tolist(), calls=calls, fit_mae_rad=loss)
