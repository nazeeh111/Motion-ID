"""Native MuJoCo backend. mj_step owns integration and gravity."""

import math

import mujoco as mj
import numpy as np

from . import intervals
from .model import Model, State, drive, pack_state, unpack_state
from .records import DT, G, Rig


def pendulum_xml(
    rig: Rig, armature, zero=0.0, actuator='<motor joint="shaft"/>', joint_attributes=""
):
    # Represent the measured first and second moments with one equivalent body.
    # Reserve a tiny part of the rotor inertia for a positive COM inertia even
    # on the no-load rig. The sum is invariant.
    mass = max(rig.arm_mass + rig.payload_mass, 1e-4)
    radius = rig.gravity / (G * mass)
    y = radius * math.sin(zero)
    z = -radius * math.cos(zero)
    center = max(0.0, rig.inertia - mass * radius**2) + 1e-8
    return f"""<mujoco model="md300-{rig.output}">
  <option timestep="{DT}" gravity="0 0 -{G}" integrator="Euler"/>
  <worldbody>
    <body name="pendulum">
      <inertial pos="0 {y} {z}" mass="{mass}" diaginertia="{center} {center} {center}"/>
      <joint name="shaft" type="hinge" axis="1 0 0" armature="{armature - 1e-8}" {joint_attributes}/>
      <geom type="capsule" fromto="0 0 0 0 0 -{max(0.01, rig.arm_length)}"
            size=".004" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>{actuator}</actuator>
</mujoco>"""


class Native:
    """One unconstrained servo. Save only quantities that affect future steps."""

    def __init__(self, model: Model, rig: Rig):
        model.check_rig(rig)
        self.model, self.rig = model, rig
        p = model.params
        self.xml = pendulum_xml(rig, p.armature_kg_m2, p.zero_rad)
        self.m = mj.MjModel.from_xml_string(self.xml)
        self.d = mj.MjData(self.m)
        self._coeff = intervals.coefficients(model.uncertainty, rig) if model.adaptive else None
        self.reset(0.0, 0.0)

    def _set(self, s, memory=intervals.ZERO):
        self._memory = memory
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[0] = s.q_rad
        self.d.qvel[0] = s.v_rad_s
        self.previous = s.previous_goal_rad
        self.tick = s.tick
        self.d.time = s.tick * DT
        mj.mj_forward(self.m, self.d)

    def reset(self, q, goal, velocity=0.0):
        self._set(State(float(q), float(velocity), float(goal)))

    def snapshot(self):
        state = State(float(self.d.qpos[0]), float(self.d.qvel[0]), self.previous, self.tick)
        return pack_state(self.model, self.rig, state, self._memory)

    def restore(self, obj):
        self._set(*unpack_state(self.model, self.rig, obj))

    @property
    def radius(self):
        """Current interval half-width, in radians."""
        if not self._coeff:
            return (
                None if self.model.uncertainty is None else self.model.uncertainty["radius_rad"]
            )
        if not self.tick:
            return 0.0
        return intervals.radius(
            self._coeff,
            self._memory,
            self.d.qvel[0],
            self.previous - self.d.qpos[0],
            self.rig.kp,
        )

    def step(self, goal, enabled=True):
        goal = float(goal)
        if not -math.pi <= goal <= math.pi or enabled not in (True, False):
            raise ValueError("Expected a radian goal and binary enable")
        if self.m.opt.timestep != DT:
            raise ValueError("A changed MuJoCo timestep violates the calibrated contract")
        old_time = self.d.time
        q, v = float(self.d.qpos[0]), float(self.d.qvel[0])
        self.d.ctrl[0] = drive(
            self.model.params, self.rig, q, v, self.previous, goal, enabled, self.model.response
        )
        mj.mj_step(self.m, self.d)
        if self._coeff:
            self._memory = intervals.advance(
                self._memory,
                float(self.d.qvel[0]) - v,
                goal - float(self.d.qpos[0]),
                self.rig.kp,
                enabled,
            )
        self.previous, self.tick = goal, self.tick + 1
        if self.d.time != old_time + DT or not all(
            map(math.isfinite, (self.d.qpos[0], self.d.qvel[0]))
        ):
            raise FloatingPointError("MuJoCo time or state diverged")
        return float(self.d.qpos[0])


def rollout_native(model, rig, initial_rad, commands, enabled):
    bench = Native(model, rig)
    bench.reset(initial_rad, commands[0])
    y = np.empty(len(commands))
    y[0] = initial_rad
    for i in range(len(commands) - 1):
        y[i + 1] = bench.step(commands[i], enabled[i])
    return y
