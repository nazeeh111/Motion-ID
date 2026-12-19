"""Extract the training tutorial or the three predeclared demonstration sweeps."""

import argparse
import json
import zipfile
from pathlib import Path

from motion_id import import_md300
from motion_id.records import digest, encode

from .design import AXES, CHIRP
from .study import Study

# Fit only. The two calibration files include both powered and coast phases overall.
TUTORIAL = {
    "fit-light": ("fit", CHIRP, 2, 80),
    "fit-heavy": ("fit", CHIRP, 6, 80),
    "fit-sine": ("fit", "sin_sin", 5, 40),
    "fit-ramp": ("fit", "up_and_down", 4, 80),
    "cal-sine": ("calibration", "sin_sin", 4, 80),
    "cal-release": ("calibration", "lift_and_drop", 2, 40),
}


def write(target, content):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_bytes() == content:
        return
    with target.open("xb") as f:
        f.write(content)


def extract(study, dest, tutorial):
    if tutorial:
        chosen = {name: ("side", *key) for name, key in TUTORIAL.items()}
    else:
        chosen = {f"{axis}-sweep": (axis, "sweep", CHIRP, 7, 40) for axis in AXES}
    with zipfile.ZipFile(study.archive) as z:
        for name, cond in chosen.items():
            (row,) = [
                r
                for r in study.rows
                if tuple(r[k] for k in ("axis", "role", "family", "rank", "kp")) == cond
            ]
            raw = z.read(row["member"])
            if digest(raw) != row["source"]:
                raise ValueError("Changed recording")
            r = import_md300(raw)
            write(dest / f"{name}.json", encode(r.payload()))
            print(name, row["member"], r.source_sha256)
            if tutorial and name == "fit-ramp":
                write(
                    dest / "rig.json", (json.dumps(r.rig.payload(), indent=2) + "\n").encode()
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--tutorial", action="store_true")
    a = p.parse_args()
    extract(Study(a.archive), a.destination, a.tutorial)
