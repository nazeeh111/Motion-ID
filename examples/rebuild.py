"""Fit and score complete real recordings, offline. Run from a checkout."""

import argparse
import json
from pathlib import Path

from motion_id import Model, Recording, Rig, fit, import_csv, replay, score

here = Path(__file__).resolve().parent / "hip"


def rebuild(path, fast=False, backend="scalar"):
    rig = Rig(**json.loads((here / "rig.json").read_text()))
    train = [import_csv(here / "lift.csv", rig, "lift_and_drop", "1")]
    train.extend(Recording.load(p) for p in sorted(here.glob("fit-*.json")))
    calibration = [Recording.load(here / "calibration.json")]
    model = fit(train, calibration=calibration, fast=fast, budget=256)
    model.export(path)
    held_out = Recording.load(here / "validation.json")
    restored = Model.load(path)
    predicted = replay(restored, held_out, backend=backend)
    return score(held_out, predicted, restored.uncertainty)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fast", action="store_true")
    cli.add_argument("--backend", choices=("scalar", "torch", "mujoco"), default="scalar")
    cli.add_argument("--out", default="local/servo.json", type=Path)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(rebuild(args.out, args.fast, args.backend), indent=2))
