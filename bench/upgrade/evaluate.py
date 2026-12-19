"""Score the frozen study with one initialization per physical recording."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from motion_id import Model, replay
from motion_id.intervals import radii
from motion_id.records import digest

from .design import AXES, FRESH
from .examples import write
from .freeze import check_seal
from .metrics import aggregate_test, equal_width, measured, paired
from .select import CANDIDATES, SELECTION, asset, locked, predict
from .study import PLAN_SHA, Study, save

LABELS = ("axis", "role", "source", "member", "family", "cell", "rank", "kp")


def review_frozen(study, root):
    check_seal(root)
    return {a: locked(study, root, a) for a in AXES}


def run(study, root, *, traces=False):
    root = Path(root)
    # Verify every axis and all controls before opening any held-out file.
    subjects = review_frozen(study, root)
    frozen = digest((root / SELECTION).read_bytes())
    inventory = []
    methods = (*CANDIDATES, "selected")
    scores = {k: [] for k in methods}
    rows = []
    trajectories = []
    for axis in AXES:
        models, decision = subjects[axis]
        runs = study.held_out(axis)
        metadata = [study.index[r.source_sha256] for r in runs]
        inventory.extend(metadata)
        outputs = [
            {"row": row, "position": r.position} for row, r in zip(metadata, runs, strict=True)
        ]
        released = Model.load(asset(root, axis))
        selected = decision["selected"]
        for k in methods:
            band = released.uncertainty if k == "selected" else decision["bands"][k]
            preds = (
                [replay(released, r) for r in runs]
                if k == "selected"
                else predict(root, axis, k, runs, models)
            )
            for r, y, raw, record in zip(runs, preds, metadata, outputs, strict=True):
                metrics = measured(r, y, band)
                scores[k].append(metrics)
                if k == "selected":
                    if not np.array_equal(y, record[selected][0]):
                        raise ValueError("Packaged predictor changed")
                else:
                    rows.append(
                        dict(
                            method=k,
                            **{name: raw[name] for name in LABELS},
                            payload_kg=r.rig.payload_mass,
                            **metrics,
                        )
                    )
                if traces or k in (
                    "selected",
                    "matched",
                    "profiled-fixed",
                    "legacy",
                    "nominal",
                    selected,
                ):
                    record[k] = (y, radii(band, r, y))
            print(axis, k, len(preds), flush=True)
        if traces:
            for r, record in zip(runs, outputs, strict=True):
                store_trace(root, r, record)
        trajectories.extend(outputs)
    if len(inventory) != 254 or sum(x["axis"] in FRESH for x in inventory) != 169:
        raise ValueError("Incomplete test")
    if digest((root / SELECTION).read_bytes()) != frozen:
        raise RuntimeError("Selection changed while scoring")
    review_frozen(study, root)
    result = root / "results/v02"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    csv_bytes = buf.getvalue().encode()
    write(result / "trajectories.csv", csv_bytes)
    summary = dict(
        selection_sha256=frozen,
        plan_sha256=PLAN_SHA,
        trajectories_sha256=digest(csv_bytes),
        methods=list(CANDIDATES),
        unit="rad, s, dimensionless fractions",
        devices={k: v[1]["selected"] for k, v in subjects.items()},
        groups=aggregate_test(inventory, scores),
    )
    save(result / "summary.json", summary)
    save(
        result / "paired.json",
        {baseline: paired(inventory, scores, baseline) for baseline in ("matched", "legacy")},
    )
    save(result / "equal-width.json", equal_width(trajectories))
    for name in ("fresh-sweep", "fresh", "hip-sweep", "hip"):
        stats = summary["groups"][name]
        for m in ("legacy", "matched", "selected"):
            q = stats[m]
            print(
                name,
                m,
                "n",
                q["runs"],
                "MAE",
                q["mae_rad"],
                "end",
                q["abs_drift_rad"],
                "tail",
                q["final_second_mae_rad"],
                "coverage",
                q["coverage"],
                "width",
                q["width_rad"],
                "score",
                q["interval_score_rad"],
                flush=True,
            )


def store_trace(root, r, record):
    """The table is authoritative. Full numerical traces are optional local outputs."""
    folder = root / "local/v02-traces"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (r.source_sha256 + ".npz")
    arrays = dict(measured=r.position, goal=r.command, enabled=r.enabled)
    for name in ("selected", *CANDIDATES):
        arrays[name], arrays[name + "_radius"] = record[name]
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if not all(np.array_equal(saved[n], a) for n, a in arrays.items()):
                raise ValueError(f"Different trace already exists at {path}")
        return
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--traces", action="store_true")
    args = parser.parse_args()
    run(Study(args.archive), args.destination, traces=args.traces)
