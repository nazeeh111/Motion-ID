"""Prepare small offline teaching records or the predeclared release sweep."""

import argparse
from pathlib import Path

from motion_id.records import encode

from ..upgrade.examples import write
from ..upgrade.study import read
from .plan import SWEEP
from .study import Study, paths


def tutorial(study, root):
    dest = root / "examples/st3025"
    for role, count in (("fit", 3), ("calibration", 2), ("validation", 1)):
        panel = study.development(role)
        chirps = [r for r in panel if r.family == SWEEP]
        other = [r for r in panel if r.family != SWEEP]
        picks = [chirps[0], chirps[-1], other[0]] if role == "fit" else [chirps[0], other[0]]
        for i, r in enumerate(picks[:count]):
            write(dest / f"{role}-{i}.json", encode(r.payload()))
        if role == "fit":
            write(dest / "rig.json", encode(picks[0].rig.payload()))


def package(study, root):
    from .freeze import verify_seal
    from .select import DECISION

    verify_seal(root)
    report = read(root / "results/st3025/summary.json")
    decision = read(root / DECISION)
    choice = (
        "limited"
        if decision["validation_choice"] == "limited" and all(report["qualification"].values())
        else "bam-m3"
    )
    if choice != report["retained"]:
        raise ValueError("Inconsistent deployed model")
    (sweep,) = [
        r
        for r in study.testing(root)
        if r.family == SWEEP and r.rig.kp == 8 and study.index[r.source_sha256]["rank"] == 5
    ]
    path, _ = paths(root, choice)
    directory = root / "src/motion_id/st3025/assets"
    write(directory / "model.json", path.read_bytes())
    write(directory / "sweep.json", encode(sweep.payload()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--tutorial", action="store_true")
    args = p.parse_args()
    (tutorial if args.tutorial else package)(Study(args.archive), args.destination)
