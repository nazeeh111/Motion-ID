"""Check the tested candidates and the subsequent release choices using only NumPy."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from motion_id import Model
from motion_id.records import digest
from motion_id.release import RETAINED

from .deploy import retained_path, times
from .design import AXES
from .metrics import paired
from .pairs import pairs
from .select import SELECTION
from .study import ROOT, read
from .train import paths
from .verify import close, receipts, require, table, verify


def check(root):
    original = verify(root)
    records, decisions = receipts(root)
    folder = root / "results/v02"
    deploy = read(folder / "deployment.json")
    require(
        deploy["selection_sha256"] == digest((root / SELECTION).read_bytes()),
        "Decision mismatch",
    )
    require(
        deploy["trajectories_sha256"] == digest((folder / "trajectories.csv").read_bytes()),
        "CSV mismatch",
    )
    parity = read(folder / "deployment-parity.json")
    limits = dict(q_rad=1e-9, v_rad_s=1e-7, radius_rad=1e-9)
    require(parity["tolerances"] == limits and parity["dtype"] == "float64", "Parity contract")
    for axis in AXES:
        output = deploy["outputs"][axis]
        method = RETAINED[axis]
        path = retained_path(root, axis)
        m = Model.load(path)
        baseline = Model.load(paths(root, axis, method)[0])
        require(
            output["selected"] == method == m.provenance["chosen_method"], "Unexpected plant"
        )
        require(
            replace(m, provenance=baseline.provenance) == baseline, "Changed release dynamics"
        )
        for key, value in baseline.provenance.items():
            require(m.provenance[key] == value, "Training provenance changed")
        p = parity["outputs"][axis]
        require(
            digest(path.read_bytes()) == output["model_sha256"] == p["model_sha256"],
            "Different assets",
        )
        require(output["file"] == path.relative_to(root).as_posix(), "Different asset path")
        require(
            p["runs"] == original[axis][method]["runs"]
            and p["ticks"] == original[axis][method]["ticks"],
            "Incomplete parity",
        )
        require(
            set(p["maxima"]) == {"fused", "eager", "restored_fused", "restored_eager"},
            "Missing backend",
        )
        for row in p["maxima"].values():
            require(
                all(0 <= row[k] <= limit for k, limit in limits.items()),
                "Inconsistent simulation",
            )
        require(
            (folder / f"training-{axis}-{method}.json").exists(), "Missing isolated measurement"
        )
        close(output["training"], times(root, axis, decisions[axis]))
    for label, group in original.items():
        axis = label.split("-")[0]
        which = RETAINED[axis] if axis in AXES else "matched"
        close(deploy["groups"][label]["selected"], group[which], label)
        for method in ("matched", "legacy", "profiled"):
            close(deploy["groups"][label][method], group[method], label)
    rows = table(folder / "trajectories.csv", records, decisions)
    rows["selected"] = [rows[RETAINED[r["axis"]]][i] for i, r in enumerate(records)]
    close(deploy["against_old_schedule"], paired(records, rows, "legacy"))
    with (folder / "paired-runs.csv").open(newline="") as f:
        for expected, actual in zip(
            pairs(root, validate=False), csv.DictReader(f), strict=True
        ):
            require(actual == {k: str(v) for k, v in expected.items()}, "Incorrect pair")
    print("Verified retained models, timing, paired scores and post-selection parity", RETAINED)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    check(p.parse_args().root)
