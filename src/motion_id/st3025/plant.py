"""Causal ST3025 reference. One step consumes a goal and the current enable bit."""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..model import score as point_score
from ..records import DT, digest, encode, number
from .records import Rig

SCHEMA = "motion-id/st3025/1"
STATE = "motion-id/st3025-state/1"
HISTORY = 8
FEATURES = ("floor", "disabled", "disabled_inertia", "speed", "gap", "saturation", "load_ratio")
CONTRACT = dict(
    device="Waveshare ST3025",
    mode="voltage position, I=D=0, internal profiles off",
    control="radians, P gain and voltage from the rig, 1.0 normalized duty limit",
    dt_s=DT,
    integration="semi-implicit Euler",
    initial="q[0], v=0, prefill with goal[0]",
    input="goal[k] and enable[k] apply over [k,k+1)",
    output="position[k] before stepping",
    off="zero motor torque, retained bearing and load friction",
    geometry="uniform rod and point load, down at zero",
    state=["q_rad", "v_rad_s", "previous_goals_rad", "last_enabled", "tick"],
    previous_goals="eight goals, newest first, fractional lag up to 40 ms",
    reset="explicit episode start, only selected environments",
)
BOUNDS = (
    (1.7, 8.0),
    (0.32, 1.5),
    (0.135, 0.88),
    (0.00015, 0.009),
    (0.005, 0.2),
    (0.0001, 0.065),
    (0, 0.22),
    (-0.1, 0.1),
    (0, 0.04),
    (1.7, 8.0),
)


@dataclass(frozen=True)
class Params:
    stall_12v_nm: float = 4.0
    kp_nm_per_rad: float = 0.72
    drag_nm_s_rad: float = 0.34
    armature_kg_m2: float = 0.0011
    dry_nm: float = 0.05
    viscous_nm_s_rad: float = 0.012
    load_friction: float = 0.025
    zero_rad: float = 0.0
    delay_s: float = 0.005
    torque_limit_nm: float | None = None

    def __post_init__(self):
        for (name, x), (lo, hi) in zip(asdict(self).items(), BOUNDS, strict=True):
            if name == "torque_limit_nm" and x is None:
                continue
            if not number(x) or not lo <= x <= hi:
                raise ValueError(f"Invalid {name}")

    def vector(self):
        return np.array(
            [0.0 if x is None else x for x in asdict(self).values()], dtype=np.float64
        )


@dataclass(frozen=True)
class Band:
    """Fixed M3 radius, or a learned scale with two empirical multipliers."""

    coefficients_rad: tuple
    powered: float
    unpowered: float
    calibration_runs: int
    method: str
    target: float = 0.90

    def __post_init__(self):
        values = tuple(self.coefficients_rad)
        if (
            self.method not in ("constant", "conditional")
            or self.target != 0.90
            or len(values) != len(FEATURES)
            or type(self.calibration_runs) is not int
            or self.calibration_runs < 1
            or any(
                not number(x) or not 0 <= x <= 1000
                for x in (*values, self.powered, self.unpowered)
            )
            or self.method == "constant"
            and (any(values[1:]) or self.powered != 1 or self.unpowered != 1)
        ):
            raise ValueError("Invalid ST3025 interval")
        object.__setattr__(self, "coefficients_rad", values)

    def vector(self):
        return np.asarray(
            (*self.coefficients_rad, self.powered, self.unpowered), dtype=np.float64
        )

    def payload(self):
        return {
            **asdict(self),
            "coefficients_rad": dict(zip(FEATURES, self.coefficients_rad, strict=True)),
        }

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict) or set(d.get("coefficients_rad", {})) != set(FEATURES):
            raise ValueError("Invalid ST3025 interval coefficients")
        return cls(
            **{**d, "coefficients_rad": tuple(d["coefficients_rad"][k] for k in FEATURES)}
        )


def features(r, y):
    """Features after a tick. Euler output differences recover velocity."""
    v = np.abs(np.diff(y) / DT)
    q = y[1:]
    gap = np.abs(r.command[:-1] - q)
    on = r.enabled[:-1]
    off = ~on
    return np.column_stack(
        (
            np.ones_like(q),
            off,
            off * min(1.0, 20 * r.rig.inertia),
            np.minimum(v / 8, 2) * on,
            gap * on,
            np.clip(0.2 * gap * r.rig.kp - 0.65, 0, 1) * on,
            np.abs(np.sin(q)) * r.rig.gravity / (0.5 * r.rig.kp) * on,
        )
    )


def radius(b, rig, q, v, previous, enabled, tick):
    if b is None:
        return None
    base, disabled, inertia, speed, gap, sat, load = b.coefficients_rad
    if b.method == "constant":
        return base
    if not tick:
        return 0.0
    if not enabled:
        return (base + disabled + inertia * min(1.0, 20 * rig.inertia)) * b.unpowered
    err = abs(previous - q)
    return (
        base
        + speed * min(2.0, abs(v) / 8)
        + gap * err
        + sat * min(1.0, max(0.0, 0.2 * err * rig.kp - 0.65))
        + load * abs(math.sin(q)) * rig.gravity / (0.5 * rig.kp)
    ) * b.powered


@dataclass(frozen=True)
class Model:
    params: Params
    band: Band | None = None
    limits: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if (
            not isinstance(self.params, Params)
            or self.band is not None
            and not isinstance(self.band, Band)
            or not isinstance(self.limits, dict)
            or not isinstance(self.provenance, dict)
        ):
            raise ValueError("Invalid ST3025 model")
        encode(self.payload())

    def payload(self):
        return dict(
            schema=SCHEMA,
            contract=CONTRACT,
            parameters=asdict(self.params),
            uncertainty=self.band.payload() if self.band else None,
            limits=self.limits,
            provenance=self.provenance,
        )

    def export(self, path):
        Path(path).write_text(
            json.dumps(self.payload(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_bytes())
        if (
            data.get("schema") != SCHEMA
            or data.get("contract") != CONTRACT
            or set(data.get("parameters", {})) != set(Params.__dataclass_fields__)
        ):
            raise ValueError("Invalid plant contract")
        band = data["uncertainty"]
        m = cls(
            Params(**data["parameters"]),
            None if band is None else Band.from_dict(band),
            data["limits"],
            data["provenance"],
        )
        if data != m.payload():
            raise ValueError("Unknown model fields")
        return m

    def key(self, rig):
        if not isinstance(rig, Rig):
            raise ValueError("Expected ST3025 rig")
        return digest(
            encode(
                [
                    SCHEMA,
                    CONTRACT,
                    rig.payload(),
                    asdict(self.params),
                    self.band.payload() if self.band else None,
                ]
            )
        )

    def radii(self, r, y):
        if not self.band:
            return None
        if np.shape(y) != (len(r),) or not np.isfinite(y).all():
            raise ValueError("Expected a complete rollout")
        b = self.band
        if b.method == "constant":
            return np.full(len(r), b.coefficients_rad[0])
        coeff = np.array(b.coefficients_rad)
        return np.r_[
            0.0,
            (features(r, np.asarray(y)) @ coeff)
            * np.where(r.enabled[:-1], b.powered, b.unpowered),
        ]

    def outside_fit(self, r):
        if not self.limits:
            return ["no_fit_envelope"]
        x = {**r.rig.payload(), "inertia_kg_m2": r.rig.inertia, "duration_s": r.duration}
        names = [k for k, v in x.items() if v < self.limits[k][0] or v > self.limits[k][1]]
        if r.rig.kp not in self.limits["gains"]:
            names.append("unseen_gain")
        lo, hi = self.limits["command_rad"]
        if r.command.min() < lo or r.command.max() > hi:
            names.append("command_rad")
        return names


def snapshot(model, rig, q, v, goals, on, tick):
    d = dict(
        schema=STATE,
        dt_s=DT,
        key=model.key(rig),
        q_rad=float(q),
        v_rad_s=float(v),
        previous_goals_rad=list(map(float, goals)),
        last_enabled=bool(on),
        tick=int(tick),
    )
    parse(model, rig, d)
    return d


def parse(model, rig, d):
    if (
        not isinstance(d, dict)
        or set(d) != {"schema", "dt_s", "key", *CONTRACT["state"]}
        or d["schema"] != STATE
        or d["dt_s"] != DT
        or d["key"] != model.key(rig)
        or not number(d["q_rad"])
        or not number(d["v_rad_s"])
        or abs(d["v_rad_s"]) >= 100
        or type(d["tick"]) is not int
        or not 0 <= d["tick"] < 2**53
        or type(d["last_enabled"]) is not bool
        or not isinstance(d["previous_goals_rad"], list)
        or len(d["previous_goals_rad"]) != HISTORY
        or any(not number(g) or abs(g) > math.pi for g in d["previous_goals_rad"])
    ):
        raise ValueError("Incompatible ST3025 state")
    return (
        d["q_rad"],
        d["v_rad_s"],
        tuple(d["previous_goals_rad"]),
        d["last_enabled"],
        d["tick"],
    )


def lagged(delay, history, goal):
    d = delay / DT
    i = int(d)
    f = d - i
    current = history[i - 1] if i else goal
    return (1 - f) * current + f * history[i] if f else current


def torque(p, rig, q, v, delayed, enabled):
    duty = max(-1.0, min(1.0, (delayed - q) * rig.kp * p.kp_nm_per_rad / p.stall_12v_nm))
    motor = (
        (p.stall_12v_nm * (rig.voltage_v / 12) * duty - p.drag_nm_s_rad * v) if enabled else 0.0
    )
    if p.torque_limit_nm is not None:
        motor = min(p.torque_limit_nm, max(-p.torque_limit_nm, motor))
    gravity = -rig.gravity * math.sin(q + p.zero_rad)
    budget = p.dry_nm + p.load_friction * abs(motor - gravity) + p.viscous_nm_s_rad * abs(v)
    stop = (rig.inertia + p.armature_kg_m2) * v / DT + (motor + gravity)
    return motor, min(budget, max(-budget, stop)), gravity


def transition(p, rig, q, v, delayed, enabled):
    motor, friction, gravity = torque(p, rig, q, v, delayed, enabled)
    v += DT * ((motor + gravity) - friction) / (rig.inertia + p.armature_kg_m2)
    if not math.isfinite(v) or abs(v) >= 100:
        raise FloatingPointError("ST3025 velocity out of range")
    return q + DT * v, v


def rollout(model, rig, initial, commands, enabled):
    if not isinstance(rig, Rig) or not math.isfinite(initial):
        raise ValueError("Invalid starting condition")
    goals = np.asarray(commands, dtype=float)
    flags = np.asarray(enabled)
    if (
        goals.ndim != 1
        or not goals.size
        or goals.shape != flags.shape
        or not np.isfinite(goals).all()
        or np.abs(goals).max() > math.pi
        or not np.all((flags == 0) | (flags == 1))
    ):
        raise ValueError("Expected radian goals and enable bits")
    y = np.empty_like(goals)
    y[0] = q = float(initial)
    v = 0.0
    history = (float(goals[0]),) * HISTORY
    for i in range(len(y) - 1):
        u = float(goals[i])
        delayed = lagged(model.params.delay_s, history, u)
        q, v = transition(model.params, rig, q, v, delayed, bool(flags[i]))
        y[i + 1] = q
        history = (u, *history[:-1])
    return y


def replay(model, r, backend="scalar"):
    if backend == "scalar":
        return rollout(model, r.rig, r.position[0], r.command, r.enabled)
    if backend == "mujoco":
        from .native import Native

        env = Native(model, r.rig)
        env.reset(r.position[0], r.command[0])
        return np.asarray(
            [
                r.position[0],
                *[
                    env.step(g, bool(f))
                    for g, f in zip(r.command[:-1], r.enabled[:-1], strict=True)
                ],
            ]
        )
    if backend == "torch":
        from .batch import batch_replay

        return batch_replay(model, r)
    raise ValueError("Unsupported backend")


def score(model, r, y):
    y = np.asarray(y, dtype=float)
    stats = point_score(r, y)
    if y[0] != r.position[0]:
        raise ValueError("Initial state differs from measurement")
    w = model.radii(r, y)
    if w is not None:
        e = abs(y[1:] - r.position[1:])
        stats.update(
            coverage=float(np.mean(e <= w[1:])),
            width_rad=float(2 * w[1:].mean()),
            interval_score_rad=float(np.mean(2 * w[1:] + 20 * np.maximum(e - w[1:], 0))),
            missed_ticks=int(np.sum(e > w[1:])),
        )
    return stats
