"""Command-line interface. All operations except fetch are offline."""

import argparse
import csv
import json
from pathlib import Path

from . import (
    DT,
    Model,
    Recording,
    Rig,
    __version__,
    import_csv,
    import_md300,
    replay,
)
from .dataset import fetch, prepare
from .public import refit
from .records import OUTPUTS
from .release import example, fit, score
from .release import model as released_model


def parser():
    p = argparse.ArgumentParser(prog="motion-id", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="action", required=True)

    get = commands.add_parser("fetch", help="fetch and verify the public MD-300 archive")
    get.add_argument("archive", type=Path)
    data = commands.add_parser("prepare", help="split and resample the verified hip recordings")
    data.add_argument("archive", type=Path)
    data.add_argument("directory", type=Path)

    imp = commands.add_parser("import", help="convert a raw MD-300 JSON or an SI CSV")
    imp.add_argument("source", type=Path)
    imp.add_argument("--rig", type=Path, help="JSON with Rig fields, required for CSV")
    imp.add_argument("--family", default="custom", help="motion family for CSV input")
    imp.add_argument("-o", "--out", type=Path, required=True)
    calibrate = commands.add_parser(
        "fit", help="fit whole recordings and save an executable model"
    )
    calibrate.add_argument("runs", type=Path, nargs="+")
    calibrate.add_argument("--calibration", type=Path, nargs="+", default=[])
    calibrate.add_argument("--budget", type=int, default=1024)
    calibrate.add_argument("--seed", type=int, default=42)
    calibrate.add_argument("--fast", action="store_true", help="compile the C99 loss with cc")
    calibrate.add_argument(
        "--variant",
        choices=["recommended", "auto", "profiled", "motion", "bam-m3"],
        default="recommended",
    )
    calibrate.add_argument("-o", "--out", type=Path, required=True)
    export = commands.add_parser("export", help="validate and export a versioned JSON model")
    export.add_argument("model", type=Path)
    export.add_argument("-o", "--out", type=Path, required=True)
    run = commands.add_parser("replay", help="free-run and compare to the recording")
    run.add_argument("model", type=Path)
    run.add_argument("run", type=Path)
    demo = commands.add_parser("demo", help="replay an included sweep without any downloads")
    demo.add_argument("axis", nargs="?", choices=OUTPUTS, default="side")
    again = commands.add_parser(
        "refit", help="rebuild a released calibration and score the demo"
    )
    again.add_argument("axis", choices=OUTPUTS)
    again.add_argument("archive", type=Path)
    again.add_argument("--fast", action="store_true", help="compile the C99 loss with cc")
    again.add_argument("-o", "--out", type=Path, required=True)
    for action in (demo, again):
        action.add_argument(
            "--profiled", action="store_true", help="use the frozen speed-curve candidate"
        )
    for action in (demo, again, run):
        action.add_argument(
            "--backend", choices=["scalar", "mujoco", "torch"], default="scalar"
        )
        action.add_argument(
            "--csv", type=Path, help="save tick-level predictions and measurements"
        )
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    paths = vars(a)
    outputs = [paths[k] for k in ("out", "csv") if paths.get(k) is not None]
    inputs = [
        paths[k]
        for k in ("run", "source", "model", "rig", "archive")
        if paths.get(k) is not None
    ]
    inputs += paths.get("runs", []) + paths.get("calibration", [])
    for dest in outputs:
        if any(
            source.resolve() == dest.resolve()
            or (dest.exists() and source.exists() and dest.samefile(source))
            for source in inputs
        ):
            p.error("Output would overwrite an input file or another output")
        inputs.append(dest)
    try:
        if a.action == "fetch":
            print(fetch(a.archive))
        elif a.action == "prepare":
            manifest = prepare(a.archive, a.directory)
            print(f"{len(manifest)} recordings in {a.directory}")
        elif a.action == "import":
            if a.source.suffix.lower() == ".csv":
                if not a.rig:
                    p.error("CSV requires --rig")
                r = import_csv(a.source, Rig(**json.loads(a.rig.read_text())), a.family)
            else:
                r = import_md300(a.source)
            r.save(a.out)
            print(f"{len(r)} samples, {r.duration:.3f} s")
        elif a.action == "fit":
            model = fit(
                map(Recording.load, a.runs),
                calibration=map(Recording.load, a.calibration),
                budget=a.budget,
                fast=a.fast,
                seed=a.seed,
                variant=a.variant,
            )
            model.export(a.out)
            print(
                json.dumps(
                    {
                        "fit_mae_rad": model.provenance["fit_mae_rad"],
                        "uncertainty": model.uncertainty,
                    }
                )
            )
        elif a.action == "export":
            Model.load(a.model).export(a.out)
        elif a.action in ("replay", "demo", "refit"):
            if a.action == "replay":
                model, r = Model.load(a.model), Recording.load(a.run)
            elif a.action == "demo":
                model, r = example(a.axis, profiled=a.profiled)
            else:
                # Complete the refit before reading the held-out example.
                original = released_model(a.axis, profiled=a.profiled)
                rebuilt = refit(original, a.archive, fast=a.fast)
                rebuilt.export(a.out)
                model = Model.load(a.out)
                _, r = example(a.axis, profiled=a.profiled)
            y = replay(model, r, a.backend)
            stats = score(r, y, model.uncertainty)
            stats.update(
                axis=model.output,
                backend=a.backend,
                variant=model.provenance.get("variant"),
                source_sha256=r.source_sha256,
            )
            if a.action == "refit":
                ship = replay(original, r)
                stats.update(
                    fitted_runs=len(model.provenance["fit"]),
                    calibration_runs=len(model.provenance["calibration"]),
                    parameters_match=model.params == original.params
                    and model.response == original.response,
                    max_abs_vs_release_rad=float(max(abs(ship - y))),
                    interval_max_abs_vs_release_rad=float(
                        max(abs(original.radii(r, ship) - model.radii(r, y)))
                    ),
                )
            stats["outside_fit_envelope"] = model.outside_fit(r)
            used = model.provenance.get("fit", []) + model.provenance.get("calibration", [])
            stats["used_for_fit_or_calibration"] = any(
                row["source_sha256"] == r.source_sha256 for row in used
            )
            if a.csv:
                radius = model.radii(r, y)
                with a.csv.open("w", newline="") as f:
                    out = csv.writer(f)
                    out.writerow(
                        [
                            "time_s",
                            "command_rad",
                            "enabled",
                            "position_rad",
                            "prediction_rad",
                            "lower_rad",
                            "upper_rad",
                        ]
                    )
                    for i, v in enumerate(y):
                        out.writerow(
                            [
                                i * DT,
                                r.command[i],
                                int(r.enabled[i]),
                                r.position[i],
                                v,
                                v - radius[i] if radius is not None else "",
                                v + radius[i] if radius is not None else "",
                            ]
                        )
            print(json.dumps(stats, indent=2, allow_nan=False))
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        TypeError,
        KeyError,
        OverflowError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
