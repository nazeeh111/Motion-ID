"""Refit the selected servo from raw public data and compare to held-out recordings.

Uses only the package and NumPy, plus cc for the optional fast objective.
The test inputs are loaded after the fit and JSON round trip.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from motion_id import DT, Model, Recording, fit, replay, score
from motion_id.dataset import load_split, prepare

ROOT = Path(__file__).resolve().parents[1]


def run(archive, out, backend="scalar", fast=False):
    out.mkdir(parents=True, exist_ok=True)
    prepared = out / "data"
    manifest = prepare(archive, prepared)
    if manifest != json.loads((ROOT / "bench/split.json").read_text()):
        raise ValueError("Split mismatch")
    reference = Model.load(ROOT / "models/md300-hip.json")
    params = reference.provenance
    model = fit(
        load_split(prepared, "fit"),
        calibration=load_split(prepared, "calibration"),
        seed=params["seed"],
        budget=params["budget"],
        variant=params["variant"],
        fast=fast,
    )
    model.export(out / "refit.json")
    model = Model.load(out / "refit.json")
    for phase in ("fit", "calibration"):
        if params[phase] != model.provenance[phase]:
            raise ValueError(f"Different {phase} membership or order")
    results = {
        "calibration_runs": len(params["calibration"]),
        "fit_runs": len(params["fit"]),
        "variant": params["variant"],
        "parameter_max_abs_difference": float(
            max(
                abs(a - b)
                for a, b in zip(
                    vars(model.params).values(), vars(reference.params).values(), strict=True
                )
            )
        ),
        "backend": backend,
        "recordings": {},
    }
    test_ids = {
        row["raw"]
        for row in manifest
        if row["role"] in {"gain120", "gait_hip", "sin_time_square"}
    }
    for case in ("drop", "gait", "chirp"):
        r = Recording.load(ROOT / f"examples/hip/{case}.json")
        if r.source_sha256 not in test_ids:
            raise ValueError("Example no longer held out")
        y = replay(model, r, backend)
        reference_y = replay(reference, r)
        np.savetxt(
            out / f"{case}.csv",
            np.column_stack(
                (np.arange(len(r)) * DT, r.command, r.enabled, r.position, y, reference_y)
            ),
            delimiter=",",
            comments="",
            header="time_s,command_rad,enabled,measured_rad,refit_rad,release_rad",
        )
        results["recordings"][case] = dict(
            score(r, y, model.uncertainty),
            source_sha256=r.source_sha256,
            release_mae_rad=score(r, reference_y)["mae_rad"],
            max_abs_vs_release_rad=float(np.max(np.abs(reference_y - y))),
        )
    (out / "report.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", choices=("scalar", "mujoco", "torch"), default="scalar")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    result = run(args.archive, args.out, args.backend, args.fast)
    print(result["variant"], result["fit_runs"], "fit runs")
    for name, row in result["recordings"].items():
        print(
            name,
            f"{row['mae_rad'] * 1000:.3f} mrad MAE, max difference from release {row['max_abs_vs_release_rad']:.3g} rad",
        )
