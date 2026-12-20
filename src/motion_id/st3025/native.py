"""Native MuJoCo integration for the ST3025 position controller."""

import math

import mujoco

from ..native import pendulum_xml
from ..records import DT
from .plant import HISTORY, lagged, parse, radius, snapshot, torque


class Native:
    def __init__(self, model, rig):
        model.key(rig)
        self.model, self.rig = model, rig
        self.xml = pendulum_xml(rig, model.params.armature_kg_m2, model.params.zero_rad)
        self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.d = mujoco.MjData(self.m)
        self.reset(0.0, 0.0)

    @property
    def radius(self):
        return radius(
            self.model.band,
            self.rig,
            float(self.d.qpos[0]),
            float(self.d.qvel[0]),
            self.history[0],
            self.enabled,
            self.tick,
        )

    def reset(self, q, goal, velocity=0.0):
        self.restore(snapshot(self.model, self.rig, q, velocity, (goal,) * HISTORY, False, 0))

    def restore(self, state):
        q, v, history, on, tick = parse(self.model, self.rig, state)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[0], self.d.qvel[0], self.d.time = q, v, tick * DT
        self.history, self.enabled, self.tick = history, on, tick
        mujoco.mj_forward(self.m, self.d)

    def snapshot(self):
        return snapshot(
            self.model,
            self.rig,
            self.d.qpos[0],
            self.d.qvel[0],
            self.history,
            self.enabled,
            self.tick,
        )

    def step(self, goal, enabled=True):
        goal = float(goal)
        if not -math.pi <= goal <= math.pi or enabled not in (True, False):
            raise ValueError("Invalid goal or enable")
        if self.m.opt.timestep != DT:
            raise ValueError("Changed physical timestep")
        p = self.model.params
        u = lagged(p.delay_s, self.history, goal)
        motor, friction, _ = torque(
            p, self.rig, float(self.d.qpos[0]), float(self.d.qvel[0]), u, enabled
        )
        before = self.d.time
        self.d.ctrl[0] = motor - friction
        mujoco.mj_step(self.m, self.d)
        if (
            self.d.time != before + DT
            or not math.isfinite(self.d.qpos[0])
            or not abs(self.d.qvel[0]) < 100
        ):
            raise FloatingPointError("Invalid MuJoCo step")
        self.history = (goal, *self.history[:-1])
        self.enabled = bool(enabled)
        self.tick += 1
        return float(self.d.qpos[0])
