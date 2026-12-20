"""One Waveshare ST3025 pendulum acquisition, with SI values and host time."""

import csv
import hashlib
import io
import json
import math
import re
import tempfile
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..records import DT, G, digest, encode, number

URL = "https://github.com/i1Cps/duck_mini_pro_headless/releases/download/st3025-bam-data-v1/waveshare_st3025_raw.zip"
SHA = "ae103fe4f05d825005944a860c5de0a0505cd629698b3b54f1f8ff0404120017"
RECORDING = "motion-id/st3025-recording/1"


def fetch(path):
    """Download the known public source only when explicitly requested."""
    path = Path(path)
    if path.exists():
        if digest(path.read_bytes()) != SHA:
            raise ValueError("Different archive already exists")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as tmp:
        key = hashlib.sha256()
        with urllib.request.urlopen(URL, timeout=120) as source:
            while block := source.read(1 << 20):
                tmp.write(block)
                key.update(block)
        if key.hexdigest() != SHA:
            raise ValueError("ST3025 archive digest mismatch")
        tmp.seek(0)
        with path.open("xb") as dest:
            dest.write(tmp.read())
    return path


@dataclass(frozen=True)
class Rig:
    """A uniform arm and end mass. Voltage is the per-run header setting."""

    payload_mass: float
    arm_mass: float
    arm_length: float
    kp: float
    voltage_v: float

    def __post_init__(self):
        limits = ((0, 1.2), (0.01, 0.12), (0.1, 0.30), (4, 32), (11.5, 12.5))
        for (k, v), (lo, hi) in zip(asdict(self).items(), limits, strict=True):
            if not number(v) or not lo <= v <= hi:
                raise ValueError(f"Unsupported ST3025 {k}, check SI units")

    @property
    def output(self):
        return "st3025"

    @property
    def inertia(self):
        return (self.payload_mass + self.arm_mass / 3) * self.arm_length**2

    @property
    def gravity(self):
        return (self.payload_mass + self.arm_mass / 2) * G * self.arm_length

    def payload(self):
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class Recording:
    rig: Rig
    command: np.ndarray
    enabled: np.ndarray
    position: np.ndarray
    family: str
    first_s: float
    source_sha256: str

    def __post_init__(self):
        if (
            not isinstance(self.rig, Rig)
            or not number(self.first_s)
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", self.family)
            or not re.fullmatch(r"[a-f0-9]{64}", self.source_sha256)
        ):
            raise ValueError("Malformed recording metadata")
        for k in ("position", "command", "enabled"):
            x = np.asarray(getattr(self, k))
            if (
                x.ndim != 1
                or x.size < 2
                or x.dtype.kind not in "fibu"
                or not np.isfinite(x).all()
            ):
                raise ValueError("Expected finite recording arrays")
            if k == "enabled":
                if not ((x == 0) | (x == 1)).all():
                    raise ValueError("Invalid enable flags")
            elif x.dtype.kind == "b" or np.max(np.abs(x.astype(float))) > math.pi:
                raise ValueError("Angles must be in radians within ±pi")
            arr = x.astype(bool if k == "enabled" else np.float64, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, k, arr)
        if len(self.position) != len(self.command) or len(self.enabled) != len(self.command):
            raise ValueError("Unequal channel lengths")

    def __len__(self):
        return len(self.position)

    @property
    def duration(self):
        return (len(self) - 1) * DT

    def payload(self):
        return dict(
            schema=RECORDING,
            dt_s=DT,
            rig=self.rig.payload(),
            family=self.family,
            first_s=self.first_s,
            source_sha256=self.source_sha256,
            command_rad=self.command.tolist(),
            enabled=self.enabled.tolist(),
            position_rad=self.position.tolist(),
        )

    def save(self, path):
        Path(path).write_bytes(encode(self.payload()))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_bytes())
        if d.get("schema") != RECORDING or d.get("dt_s") != DT:
            raise ValueError("Unsupported ST3025 recording format")
        return cls(
            Rig(**d["rig"]),
            d["command_rad"],
            d["enabled"],
            d["position_rad"],
            d["family"],
            d["first_s"],
            d["source_sha256"],
        )


def _sample(t, u, on, q, rig, family, key):
    t, u, on, q = (np.asarray(v, dtype=float) for v in (t, u, on, q))
    if len(t) < 2 or any(
        x.shape != t.shape or x.ndim != 1 or not np.isfinite(x).all() for x in (t, u, on, q)
    ):
        raise ValueError("Invalid signal")
    gaps = np.diff(t)
    if np.min(gaps) <= 0 or np.max(gaps) > 2 * DT + 1e-12:
        raise ValueError("Nonmonotonic timestamps or a gap over 10 ms")
    if not np.all((on == 1) | (on == 0)) or max(np.abs(q).max(), np.abs(u).max()) > math.pi:
        raise ValueError("Invalid angle or enable flag")
    t0 = float(t[0])
    t = t - t0
    grid = np.arange(math.floor(t[-1] / DT + 1e-10) + 1) * DT
    held = np.searchsorted(t, grid + 5e-13, side="right") - 1
    return Recording(rig, u[held], on[held], np.interp(grid, t, q), family, t0, key)


def import_raw(source):
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    d = json.loads(raw)
    if d.get("motor") != "waveshare_st3025" or "dt" in d:
        raise ValueError("Expected a raw ST3025 recording")
    rig = Rig(d["mass"], d["arm_mass"], d["length"], d["kp"], d["vin"])
    fields = ("timestamp", "goal_position", "torque_enable", "position")
    channels = [[r[k] for r in d["entries"]] for k in fields]
    return _sample(*channels, rig, d["trajectory"], digest(raw))


def import_csv(path, rig, family="custom"):
    raw = Path(path).read_bytes()
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    if next(rows, None) != ["time_s", "command_rad", "enabled", "position_rad"]:
        raise ValueError("Expected time_s,command_rad,enabled,position_rad")
    points = list(rows)
    if not points or any(len(r) != 4 for r in points):
        raise ValueError("Missing or ragged data")
    return _sample(*zip(*points, strict=True), rig, family, digest(raw))
