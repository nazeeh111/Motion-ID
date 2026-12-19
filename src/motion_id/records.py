"""Read one trajectory per file. Times are seconds, angles radians, masses kg."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

DT = 0.005
G = 9.80665
FORMAT = "motion-id/recording/1"
AXIS_FORMAT = "motion-id/recording/2"
OUTPUTS = ("side", "hip", "knee")
ARCHIVE_SHA = "d0ad06eb792c02e94801a91a8fd85c342af4a6f2f82b99c413e2f5c1ebbdf1f6"
ARCHIVE_URL = (
    "https://github.com/mangdangroboticsclub/bam/releases/download/md300-data-v1/md300_logs.zip"
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(obj) -> bytes:
    return (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Rig:
    """One MD-300 output in 12 V PWM mode, kd=400, measured pendulum geometry."""

    kp: float
    arm_mass: float
    arm_length: float
    payload_mass: float
    payload_offset: float
    payload_inertia: float
    output: str = "hip"

    def payload(self):
        """Keep existing hip recordings and snapshot keys byte-compatible."""
        fields = asdict(self)
        if self.output == "hip":
            fields.pop("output")
        return fields

    def __post_init__(self):
        if self.output not in OUTPUTS:
            raise ValueError("Expected side, hip or knee output")
        if not all(number(v) and v >= 0 for k, v in asdict(self).items() if k != "output"):
            raise ValueError("Rig parameters must be finite and nonnegative")
        if not 40 <= self.kp <= 160:
            raise ValueError("Expected kp between 40 and 160")
        if self.arm_mass > 0 and not self.arm_length:
            raise ValueError("An arm requires positive length")
        if self.payload_mass and not (self.arm_length + self.payload_offset):
            raise ValueError("A payload requires a moment arm")
        if not self.payload_mass and self.payload_inertia:
            raise ValueError("Payload inertia without payload")
        if (
            max(
                self.arm_length,
                self.payload_offset,
                self.arm_mass,
                self.payload_mass,
                self.payload_inertia,
            )
            > 1
        ):
            raise ValueError("Check SI units and supported rig")

    @property
    def inertia(self):
        return (
            self.payload_mass * (self.arm_length + self.payload_offset) ** 2
            + self.arm_mass * self.arm_length**2 / 3
            + self.payload_inertia
        )

    @property
    def gravity(self):
        return G * (
            self.payload_mass * (self.arm_length + self.payload_offset)
            + self.arm_mass * self.arm_length / 2
        )


@dataclass(frozen=True)
class Recording:
    rig: Rig
    family: str
    module: str
    source_sha256: str
    first_s: float
    command: np.ndarray
    enabled: np.ndarray
    position: np.ndarray

    def __post_init__(self):
        if not isinstance(self.rig, Rig) or not number(self.first_s):
            raise ValueError("Invalid rig or start time")
        for s in (self.module, self.family):
            if not isinstance(s, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", s):
                raise ValueError("Invalid module or family")
        if not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256):
            raise ValueError("A source digest is required")
        for key in ("command", "enabled", "position"):
            v = np.asarray(getattr(self, key))
            if (
                v.ndim != 1
                or v.size < 2
                or v.dtype.kind not in "biuf"
                or not np.isfinite(v).all()
            ):
                raise ValueError(f"Invalid {key} samples")
            if key == "enabled" and not np.all((v == 0) | (v == 1)):
                raise ValueError("Enable must be binary")
            if key != "enabled" and (
                v.dtype.kind == "b" or np.abs(v.astype(float)).max() > math.pi
            ):
                raise ValueError("Expected servo angles in radians within ±pi")
            v = v.astype(bool if key == "enabled" else np.float64, copy=True)
            v.flags.writeable = False
            object.__setattr__(self, key, v)
        if not (len(self.command) == len(self.enabled) == len(self.position)):
            raise ValueError("Unequal channel lengths")

    def __len__(self):
        return len(self.command)

    @property
    def duration(self):
        return (len(self) - 1) * DT

    def payload(self):
        return dict(
            schema=FORMAT if self.rig.output == "hip" else AXIS_FORMAT,
            dt_s=DT,
            rig=self.rig.payload(),
            family=self.family,
            module=self.module,
            source_sha256=self.source_sha256,
            first_s=self.first_s,
            command_rad=self.command.tolist(),
            enabled=self.enabled.tolist(),
            position_rad=self.position.tolist(),
        )

    def save(self, path):
        Path(path).write_bytes(encode(self.payload()))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_bytes())
        if not isinstance(d, dict) or d.get("dt_s") != DT:
            raise ValueError("Unsupported recording schema or tick")
        rig = Rig(**d["rig"])
        if d.get("schema") != (FORMAT if rig.output == "hip" else AXIS_FORMAT):
            raise ValueError("Unsupported recording schema or tick")
        return cls(
            rig,
            d["family"],
            d["module"],
            d["source_sha256"],
            d["first_s"],
            d["command_rad"],
            d["enabled"],
            d["position_rad"],
        )


def _sample(t, cmd, enable, pos, rig, family, module, sha):
    """ZOH only on inputs. Interpolated labels are never fed to the model."""
    t, cmd, enable, pos = (np.asarray(x, dtype=float) for x in (t, cmd, enable, pos))
    if len(t) < 2 or not all(
        v.shape == t.shape and np.isfinite(v).all() for v in (t, cmd, enable, pos)
    ):
        raise ValueError("Need finite samples on a common clock")
    if np.any(np.diff(t) <= 0) or np.any(np.diff(t) > 2 * DT + 1e-12):
        raise ValueError("Non-monotonic time or a gap over 10 ms")
    if np.any((enable != 0) & (enable != 1)):
        raise ValueError("Invalid torque enable")
    if np.any(np.abs(cmd) > math.pi) or np.any(np.abs(pos) > math.pi):
        raise ValueError("Angles outside supported range")
    elapsed = t - t[0]
    grid = np.arange(math.floor(elapsed[-1] / DT + 1e-10) + 1) * DT
    # Round only sub-picosecond representation noise at a grid boundary.
    idx = np.searchsorted(elapsed, grid + 5e-13, side="right") - 1
    return Recording(
        rig,
        family,
        module,
        sha,
        float(t[0]),
        cmd[idx],
        enable[idx],
        np.interp(grid, elapsed, pos),
    )


def import_csv(path, rig: Rig, family="custom", module="custom") -> Recording:
    """Use SI values. First sample must be from a stationary initialization."""
    raw = Path(path).read_bytes()
    reader = csv.reader(raw.decode("utf-8-sig").splitlines())
    if next(reader, None) != ["time_s", "command_rad", "enabled", "position_rad"]:
        raise ValueError("Expected time_s,command_rad,enabled,position_rad")
    rows = list(reader)
    if not rows or any(len(row) != 4 for row in rows):
        raise ValueError("Missing or ragged CSV data")
    return _sample(*zip(*rows, strict=True), rig, family, module, digest(raw))


def import_md300(source) -> Recording:
    """Read one raw MangDang MD-300-150 run, preserving the transmission."""
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    doc = json.loads(raw)
    if (
        "dt" in doc
        or doc["motor"] != "md300"
        or type(doc["servo_id"]) is not int
        or not 1 <= doc["servo_id"] <= 12
        or doc["sample_scheme"] != "set_pos_reply_lag1"
    ):
        raise ValueError("Expected a raw MD-300 log with lag-one frame stamps")
    for k, v in dict(
        at32_control_mode=1,
        at32_pwm_scale=0.001,
        at32_ki_position=0,
        at32_max_pwm_duty_cycle=0.99,
        at32_kd_position=400,
        at32_kp_position=doc["kp"],
        cur_cap_ma=1500,
        supply_v=12,
    ).items():
        if not number(doc[k]) or not math.isclose(doc[k], v, rel_tol=1e-6):
            raise ValueError(f"Unsupported firmware or supply setting {k}")
    rig = Rig(
        doc["kp"],
        output=OUTPUTS[(doc["servo_id"] - 1) % 3],
        **{
            k: doc["geometry_" + k]
            for k in (
                "arm_mass",
                "arm_length",
                "payload_mass",
                "payload_offset",
                "payload_inertia",
            )
        },
    )
    channels = [
        [e[k] for e in doc["entries"]]
        for k in ("timestamp", "goal_position", "torque_enable", "position")
    ]
    return _sample(*channels, rig, doc["trajectory"], str(doc["module"]), digest(raw))
