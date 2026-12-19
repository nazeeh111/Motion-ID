"""Versioned MD-300 dynamics and a standalone, causal scalar reference."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import intervals
from .records import DT, OUTPUTS, Recording, Rig, digest, encode, number

SCHEMA = "motion-id/servo/1"
AXIS_SCHEMA = "motion-id/servo/2"
STATE_SCHEMA = "motion-id/state/1"
BAND_STATE = "motion-id/state/2"
DEAD = math.radians(0.1)
DUTY_PER_DEG = 0.001
CAP = 0.99
CONTRACT = {
    "device": "MangDang MD-300-150 id_2",
    "controller": {
        "mode": 1,
        "supply_V": 12,
        "kd": 400,
        "ki": 0,
        "cap_mA": 1500,
        "duty_per_deg_per_kp": DUTY_PER_DEG,
        "max_pwm": CAP,
        "deadband_rad": DEAD,
    },
    "dt_s": DT,
    "integration": "semi-implicit Euler",
    "input": "goal_rad[k] and enable[k] drive [k,k+1)",
    "output": "position_rad[k] before stepping",
    "initial": "first angle, stationary, first goal held before t=0",
    "state": ["q_rad", "v_rad_s", "previous_goal_rad", "tick"],
    "reset": "only explicitly selected episodes",
    "rig": "one vertical pendulum, SI geometry, down at zero",
}


@dataclass(frozen=True)
class Params:
    """Effective parameters. Electrical constants are not uniquely identifiable."""

    armature_kg_m2: float = 0.0004
    stall_nm: float = 0.74
    kp_ratio: float = 1.0
    derivative_s_rad: float = 0.01148
    emf_s_rad: float = 0.05
    dry_nm: float = 0.02
    viscous_nm_s_rad: float = 0.001
    motor_friction: float = 0.1
    delay_s: float = 0.0025
    zero_rad: float = 0.0
    load_friction: float = 0.1
    brake_ratio: float = 1.0

    def __post_init__(self):
        for (key, value), (lo, hi) in zip(asdict(self).items(), BOUNDS, strict=True):
            if not number(value) or not lo <= value <= hi:
                raise ValueError(f"Invalid {key}, expected [{lo}, {hi}]")


BOUNDS = (
    (0.00012, 0.0018),
    (0.32, 1.35),
    (0.7, 1.6),
    (0, 0.02296),
    (0.25 / 12, 1.2 / 12),
    (0, 0.12),
    (0, 0.013),
    (0, 0.5),
    (0, DT),
    (-0.1, 0.1),
    (0, 0.5),
    (0.3, 1.7),
)


@dataclass(frozen=True)
class SpeedResponse:
    """Dimensionless changes in effective drive ceiling and powered loss.

    The curve is applied to shaft torque. Firmware PWM limits are unchanged.
    Values are referenced to kp=80, smoothly activated between 3 and 8 rad/s.
    """

    ceiling: float
    loss: float

    def __post_init__(self):
        if not number(self.ceiling) or not -0.1 <= self.ceiling <= 0.30:
            raise ValueError("Invalid speed-dependent torque ceiling")
        if not number(self.loss) or not -0.15 <= self.loss <= 0.15:
            raise ValueError("Invalid speed-dependent motor loss")

    def factors(self, kp):
        return (
            max(-0.10, min(0.30, self.ceiling * 80 / kp)),
            max(-0.15, min(0.15, self.loss * 80 / kp)),
        )


@dataclass(frozen=True)
class Model:
    params: Params
    provenance: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)
    uncertainty: dict | None = None
    output: str = "hip"
    response: SpeedResponse | None = None

    def __post_init__(self):
        if not isinstance(self.params, Params):
            raise ValueError("Invalid parameters")
        if self.response is not None and not isinstance(self.response, SpeedResponse):
            raise ValueError("Invalid actuator response")
        if self.output not in OUTPUTS:
            raise ValueError("Unknown MD-300 output")
        if not all(isinstance(x, dict) for x in (self.provenance, self.limits)):
            raise ValueError("Invalid model metadata")
        intervals.validate(self.uncertainty)
        encode(self.payload())

    @property
    def adaptive(self):
        return intervals.adaptive(self.uncertainty)

    def radii(self, recording, prediction):
        """Half-widths in radians, or None if this model lacks calibration."""
        self.check_rig(recording.rig)
        return intervals.radii(self.uncertainty, recording, prediction)

    def check_rig(self, rig):
        if not isinstance(rig, Rig) or self.output != rig.output:
            raise ValueError(f"Expected a {self.output} rig for this model")

    def payload(self):
        contract = copy.deepcopy(CONTRACT)
        legacy = (
            self.output == "hip"
            and self.response is None
            and (
                not self.uncertainty
                or self.uncertainty.get("method") == "trajectory-balanced-absolute-residual"
            )
        )
        if not legacy:
            contract["device"] = f"MangDang MD-300-150 id_{OUTPUTS.index(self.output) + 1}"
            contract["transmission"] = self.output
            contract["response"] = "speed-ramp/1" if self.response else "constant/1"
        if self.adaptive:
            contract["state"].extend(intervals.MEMORY)
            contract["interval"] = intervals.ADAPTIVE
        payload = dict(
            schema=SCHEMA if legacy else AXIS_SCHEMA,
            contract=contract,
            parameters=asdict(self.params),
            provenance=self.provenance,
            limits=self.limits,
            uncertainty=self.uncertainty,
        )
        if self.response:
            payload["speed_response"] = asdict(self.response)
        return payload

    def export(self, path):
        Path(path).write_text(
            json.dumps(self.payload(), allow_nan=False, indent=2, sort_keys=True) + "\n"
        )

    @classmethod
    def load(cls, path):
        doc = json.loads(Path(path).read_bytes())
        if (
            not isinstance(doc, dict)
            or doc.get("schema") not in (SCHEMA, AXIS_SCHEMA)
            or not isinstance(doc.get("contract"), dict)
        ):
            raise ValueError("Unsupported model schema or dynamics contract")
        if set(doc["parameters"]) != set(Params.__dataclass_fields__):
            raise ValueError("Missing or unknown model parameters")
        curve = doc.get("speed_response")
        if "speed_response" in doc and (
            not isinstance(curve, dict) or set(curve) != {"ceiling", "loss"}
        ):
            raise ValueError("Invalid speed response")
        model = cls(
            Params(**doc["parameters"]),
            doc["provenance"],
            doc["limits"],
            doc["uncertainty"],
            doc["contract"].get("transmission", "hip"),
            SpeedResponse(**curve) if curve is not None else None,
        )
        fields = model.payload()
        if fields["schema"] != doc["schema"] or fields["contract"] != doc["contract"]:
            raise ValueError("Unsupported model schema or dynamics contract")
        return model

    def key(self, rig):
        self.check_rig(rig)
        # Keep the legacy hip key stable. New outputs and profiled plants
        # also bind a fixed radius, including the distinction from no band.
        interval_key = []
        if self.adaptive:
            interval_key = [intervals.ADAPTIVE, intervals.coefficients(self.uncertainty, rig)]
        elif self.output != "hip" or self.response is not None:
            interval_key = [
                intervals.CONSTANT,
                None if self.uncertainty is None else float(self.uncertainty["radius_rad"]),
            ]
        return digest(
            encode(
                [
                    SCHEMA
                    if not self.response
                    else [
                        "speed-ramp/1",
                        float(self.response.ceiling),
                        float(self.response.loss),
                    ],
                    {k: float(v) for k, v in asdict(self.params).items()},
                    {k: float(v) if k != "output" else v for k, v in rig.payload().items()},
                    *interval_key,
                ]
            )
        )

    def outside_fit(self, recording: Recording):
        """Return observed fit limits crossed by this replay. These do not clip dynamics."""
        self.check_rig(recording.rig)
        if not self.limits:
            return ["no_fit_envelope"]
        r = recording
        values = {
            "kp": [r.rig.kp],
            "load_inertia_kg_m2": [r.rig.inertia],
            "gravity_amplitude_nm": [r.rig.gravity],
            "goal_rad": [float(r.command.min()), float(r.command.max())],
        }
        issues = []
        for key, seen in values.items():
            low, high = self.limits[key]
            if min(seen) < low or max(seen) > high:
                issues.append(key)
        if r.duration > self.limits["max_run_s"]:
            issues.append("max_run_s")
        return issues


@dataclass(frozen=True)
class State:
    q_rad: float
    v_rad_s: float
    previous_goal_rad: float
    tick: int = 0

    def __post_init__(self):
        if (
            not all(number(v) for v in (self.q_rad, self.v_rad_s, self.previous_goal_rad))
            or type(self.tick) is not int
            or not 0 <= self.tick < 2**53
            or abs(self.previous_goal_rad) > math.pi
        ):
            raise ValueError("Invalid servo state")


def pack_state(model, rig, state, memory=None):
    data = dict(
        schema=BAND_STATE if model.adaptive else STATE_SCHEMA,
        key=model.key(rig),
        dt_s=DT,
        **asdict(state),
    )
    if model.adaptive:
        data.update(zip(intervals.MEMORY, memory, strict=True))
        data["last_enabled"] = bool(memory[2])
    return data


def unpack_state(model, rig, obj):
    d = dict(obj)
    if (
        d.pop("schema", None) != (BAND_STATE if model.adaptive else STATE_SCHEMA)
        or d.pop("key", None) != model.key(rig)
        or d.pop("dt_s", None) != DT
    ):
        raise ValueError("Incompatible dynamics, load or state schema")
    memory = intervals.ZERO
    if model.adaptive:
        if type(d.get("last_enabled")) is not bool:
            raise ValueError("Invalid interval drive flag")
        d["last_enabled"] = float(d["last_enabled"])
        memory = tuple(d.pop(k, None) for k in intervals.MEMORY)
        if any(
            not number(x) or not 0 <= x <= bound + 1e-6
            for x, bound in zip(memory, (1.5, 1.5, 1.0), strict=True)
        ):
            raise ValueError("Invalid interval history")
    if set(d) != set(State.__dataclass_fields__):
        raise ValueError("Incomplete or unknown state fields")
    state = State(**d)
    if not state.tick and memory != intervals.ZERO:
        raise ValueError("Nonzero interval history at reset")
    return state, memory


def drive(p, rig, q, v, previous, goal, enabled, response=None):
    """Return shaft torque after friction. Gravity acts in the mechanical plant."""
    frac = p.delay_s / DT
    error = (1 - frac) * goal + frac * previous - q
    active_error = error - min(DEAD, max(-DEAD, error))
    duty = (
        active_error * rig.kp * DUTY_PER_DEG * (180 / math.pi) * p.kp_ratio
        - p.derivative_s_rad * v
    )
    effort_limit = CAP
    drag = p.emf_s_rad
    if response and enabled and abs(v) > 3:
        rise, loss = response.factors(rig.kp)
        ramp = min(1.0, (abs(v) - 3.0) / 5.0)
        effort_limit *= 1.0 + rise * ramp
        drag *= 1.0 + loss * ramp
    effort = min(effort_limit, max(-effort_limit, duty))
    motor = p.stall_nm * (effort - drag * v if enabled else -p.brake_ratio * p.emf_s_rad * v)
    bias = -rig.gravity * math.sin(q + p.zero_rad)
    budget = (
        p.dry_nm
        + abs(p.load_friction * bias - p.motor_friction * motor)
        + p.viscous_nm_s_rad * abs(v)
    )
    stop = (rig.inertia + p.armature_kg_m2) * v / DT + motor + bias
    return motor - min(budget, max(-budget, stop))


def transition(p, rig, q, v, previous, goal, enabled, response=None):
    tau = drive(p, rig, q, v, previous, goal, enabled, response)
    bias = -rig.gravity * math.sin(q + p.zero_rad)
    v += DT * (tau + bias) / (rig.inertia + p.armature_kg_m2)
    return q + DT * v, v


def rollout(model: Model, rig: Rig, initial_rad, commands, enabled):
    """Angles on the input grid. The last command has no subsequent label."""
    model.check_rig(rig)
    q = float(initial_rad)
    v = 0.0
    if not math.isfinite(q):
        raise ValueError("Non-finite initial angle")
    goals = np.asarray(commands, dtype=np.float64)
    flags = np.asarray(enabled)
    if (
        goals.ndim != 1
        or not goals.size
        or flags.shape != goals.shape
        or not np.isfinite(goals).all()
        or np.any(np.abs(goals) > math.pi)
        or not np.all((flags == 0) | (flags == 1))
    ):
        raise ValueError("Expected finite radian goals and binary enables")
    pred = np.empty_like(goals)
    pred[0] = q
    previous = float(goals[0])
    for i in range(len(goals) - 1):
        u = float(goals[i])
        q, v = transition(model.params, rig, q, v, previous, u, bool(flags[i]), model.response)
        previous = u
        pred[i + 1] = q
    if not np.isfinite(pred).all():
        raise FloatingPointError("Servo rollout diverged")
    return pred


def replay(model: Model, recording: Recording, backend="scalar"):
    args = (
        model,
        recording.rig,
        recording.position[0],
        recording.command,
        recording.enabled,
    )
    if backend == "scalar":
        return rollout(*args)
    if backend == "mujoco":
        from .native import rollout_native

        return rollout_native(*args)
    if backend == "torch":
        from .batch import rollout_batch

        return rollout_batch(*args)
    raise ValueError(f"Unsupported backend {backend}")


def score(recording: Recording, prediction, uncertainty=None):
    y = np.asarray(prediction)
    if y.shape != recording.position.shape or not np.isfinite(y).all():
        raise ValueError("Expected one finite prediction per timestamp")
    err = (y - recording.position)[1:]
    out = dict(
        n=len(err),
        seconds=recording.duration,
        mae_rad=float(np.abs(err).mean()),
        rmse_rad=float(np.sqrt(np.mean(err**2))),
        drift_rad=float(err[-1]),
        abs_drift_rad=float(abs(err[-1])),
        drift_rad_s=float(err[-1] / recording.duration),
        final_second_mae_rad=float(np.abs(err[-200:]).mean()),
    )
    for k in [1, 20, 100, 200, 600, 1000]:
        if k <= len(err):
            out[f"abs_{k}_steps_rad"] = float(abs(err[k - 1]))
            out[f"mae_through_{k}_rad"] = float(np.abs(err[:k]).mean())
    if uncertainty is not None:
        r = intervals.radii(uncertainty, recording, y)[1:]
        out.update(
            coverage=float((np.abs(err) <= r).mean()),
            width_rad=2 * float(r.mean() if intervals.adaptive(uncertainty) else r[0]),
        )
        if intervals.adaptive(uncertainty):
            out["interval_score_rad"] = float(
                np.mean(2 * r + 20 * np.maximum(np.abs(err) - r, 0.0))
            )
    return out
