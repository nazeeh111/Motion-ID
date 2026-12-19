"""Load explicitly selected, digest-checked members of the raw archive."""

import json
import os
import zipfile
from pathlib import Path

from motion_id import import_md300
from motion_id.fit import _disjoint
from motion_id.records import ARCHIVE_SHA, digest

from .design import AXES, PLAN, TEST, verified_plan
from .reference import THREADS

ROOT = Path(__file__).resolve().parents[2]
PLAN_SHA = "27518472689f94768d81505af2c97bd0b9ecffbf9f105c42ae76ae2c3166cfdb"


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    path = Path(path)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == text.encode():
        return
    with path.open("x") as f:
        f.write(text)


def threads():
    limits = {k: os.environ.get(k) for k in THREADS}
    if any(v != "1" for v in limits.values()):
        raise RuntimeError("All four thread limits must be one before import")
    return limits


class Study:
    def __init__(self, archive):
        self.archive = Path(archive)
        if digest(self.archive.read_bytes()) != ARCHIVE_SHA:
            raise ValueError("Wrong public archive")
        if digest(PLAN.read_bytes()) != PLAN_SHA:
            raise ValueError("Unrecognized test partition")
        self.rows = verified_plan()
        self.index = {r["source"]: r for r in self.rows}

    def _load(self, rows):
        result = []
        with zipfile.ZipFile(self.archive) as z:
            for row in rows:
                raw = z.read(row["member"])
                if digest(raw) != row["source"]:
                    raise ValueError("Raw member changed")
                r = import_md300(raw)
                if (
                    r.rig.output != row["axis"]
                    or r.family != row["family"]
                    or r.rig.kp != row["kp"]
                    or len(r) - 1 != row["ticks"]
                ):
                    raise ValueError("Unexpected acquisition metadata")
                result.append(r)
        _disjoint(result)
        return result

    def development(self, axis, role, *, legacy=False):
        if axis not in AXES or role not in ("fit", "calibration", "validation"):
            raise ValueError("Expected one device and one development partition")
        field = "legacy" if legacy else "role"
        rows = [r for r in self.rows if r["axis"] == axis and r[field] == role]
        if not rows or any(r["role"] in TEST for r in rows):
            raise ValueError("Unexpected test member")
        return self._load(rows)

    def held_out(self, axis):
        if axis not in AXES:
            raise ValueError("Expected one device")
        return self._load([r for r in self.rows if r["axis"] == axis and r["role"] in TEST])
