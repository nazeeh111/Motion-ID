"""Report the retained implementations without modifying the original experiment."""

import argparse
import statistics
from dataclasses import replace
from pathlib import Path

from motion_id import Model
from motion_id.records import digest
from motion_id.release import RETAINED

from .design import AXES, TEST
from .evaluate import review_frozen
from .evidence import training_report
from .examples import write
from .metrics import aggregate_test, paired
from .select import SELECTION, asset, deploy_model
from .study import ROOT, Study, read, save, threads
from .verify import close, table


def retained_path(root, axis):
    path = asset(root, axis)
    return path if RETAINED[axis] == "profiled" else path.with_name(axis + "-m3.json")


def prepare(study, root):
    subjects = review_frozen(study, root)
    for axis, (models, decision) in subjects.items():
        if decision["selected"] != "profiled":
            raise ValueError("Original selection changed")
        if RETAINED[axis] == "matched":
            m = deploy_model(models["matched"], study, decision["validation"], "matched")
            m = replace(
                m,
                provenance={
                    **m.provenance,
                    "selection_metric": "Retained comparator after evaluation of the frozen profile",
                    "retention_basis": "The candidate missed both primary fresh targets. No retuning.",
                    "validation_choice": "profiled",
                    "selection_sha256": digest((root / SELECTION).read_bytes()),
                },
            )
            save(retained_path(root, axis), m.payload())
    return subjects


def times(root, axis, decision):
    folder = root / "results/v02"
    full = read(folder / f"training-{axis}.json")
    arm = RETAINED[axis]
    name = f"training-{axis}-{arm}.json"
    if not (folder / name).exists():
        # The benchmark's isolated M3 check happened after the original seal.
        # A reproduction can reuse this explicitly recorded timing receipt.
        write(folder / name, (ROOT / "results/v02" / name).read_bytes())
    isolated = read(folder / name)
    training_report(isolated, axis, full["models"], arm)
    ratios = {}
    for key in ("cpu_s", "wall_s"):
        values = [
            r["measurements"][arm][key] / r["measurements"]["v01"][key] for r in full["blocks"]
        ]
        ratios[key] = statistics.median(values)
    if ratios["cpu_s"] > 1.05 or not decision["within_runtime"]:
        raise ValueError("Runtime ceiling exceeded")
    return dict(
        arm=arm,
        ratio_to_v01=ratios,
        rates=full["rates"][arm],
        isolated_peak_rss_mib=isolated["peak_rss_mib"],
        measurement_sha256=digest((folder / name).read_bytes()),
    )


def run(study, root):
    subjects = prepare(study, root)
    records = [r for r in study.rows if r["role"] in TEST]
    decisions = {a: item[1] for a, item in subjects.items()}
    folder = root / "results/v02"
    rows = table(folder / "trajectories.csv", records, decisions)
    original = read(folder / "summary.json")
    close(aggregate_test(records, rows), original["groups"])
    rows["selected"] = [rows[RETAINED[r["axis"]]][i] for i, r in enumerate(records)]
    useful = {name: rows[name] for name in ("selected", "matched", "legacy", "profiled")}
    groups = aggregate_test(records, useful)
    detail = {}
    for axis in AXES:
        path = retained_path(root, axis)
        model = Model.load(path)
        control = subjects[axis][0][RETAINED[axis]]
        if replace(model, provenance=control.provenance) != control:
            raise ValueError("Changed calibrated model")
        detail[axis] = dict(
            selected=RETAINED[axis],
            model_sha256=digest(path.read_bytes()),
            file=path.relative_to(root).as_posix(),
            training=times(root, axis, decisions[axis]),
        )
    save(
        folder / "deployment.json",
        dict(
            basis="Post-test retention of M3 on side and knee, retrospective profile on hip",
            selection_sha256=digest((root / SELECTION).read_bytes()),
            trajectories_sha256=digest((folder / "trajectories.csv").read_bytes()),
            outputs=detail,
            groups=groups,
            against_old_schedule=paired(records, useful, "legacy"),
        ),
    )
    print("Retained", RETAINED, flush=True)
    for name in ("fresh-sweep", "fresh"):
        print(name, {k: (v["abs_drift_rad"], v["coverage"]) for k, v in groups[name].items()})


def parity(study, root):
    import torch

    from .parity import LIMITS, compare

    threads()
    torch.set_num_threads(1)
    review_frozen(study, root)
    out = {}
    for axis in AXES:
        path = retained_path(root, axis)
        m = Model.load(path)
        runs = study.held_out(axis)
        out[axis] = dict(model_sha256=digest(path.read_bytes()), **compare(m, runs))
        print(axis, out[axis], flush=True)
    save(
        root / "results/v02/deployment-parity.json",
        dict(device="cpu", dtype="float64", tolerances=LIMITS, outputs=out),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--parity", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    fn = parity if a.parity else prepare if a.prepare_only else run
    fn(Study(a.archive), a.destination)
