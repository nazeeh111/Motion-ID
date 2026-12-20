"""Waveshare commands share path protection and trace export with the MD-300 CLI."""

import json
from pathlib import Path

from . import Recording, Rig, fetch, fit, import_csv, import_raw, refit, release_model
from .experiment import sweep_candidate
from .plant import Model, replay, score
from .public import example


def configure(commands):
    parser = commands.add_parser("st3025", help="Waveshare ST3025 pendulum identification")
    actions = parser.add_subparsers(dest="operation", required=True)
    get = actions.add_parser("fetch", help="download and verify the public ST3025 archive")
    get.add_argument("archive", type=Path)
    imp = actions.add_parser("import", help="convert a raw ST3025 recording or SI CSV")
    imp.add_argument("source", type=Path)
    imp.add_argument("--rig", type=Path, help="JSON with ST3025 Rig fields, required for CSV")
    imp.add_argument("--family", default="custom")
    train = actions.add_parser(
        "fit", help="fit complete records with optional interval calibration"
    )
    train.add_argument("runs", nargs="+", type=Path)
    train.add_argument("--calibration", type=Path, nargs="+", default=[])
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--budget", type=int, default=1024)
    train.add_argument(
        "--variant", choices=["limited", "bam-m3", "weighted-m3"], default="bam-m3"
    )
    export = actions.add_parser("export", help="validate and export executable JSON")
    export.add_argument("model", type=Path)
    rebuild = actions.add_parser(
        "refit", help="rebuild the retained model, then score the held-out sweep"
    )
    rebuild.add_argument("archive", type=Path)
    run = actions.add_parser("replay", help="score a complete recording from its initial state")
    run.add_argument("model", type=Path)
    run.add_argument("run", type=Path)
    demo = actions.add_parser("demo", help="run the included gain-8 sweep offline")
    for action in (rebuild, demo):
        action.add_argument(
            "--limited",
            action="store_true",
            help="use the experimental torque limit that missed the all-run MAE criterion",
        )
    for action in (rebuild, train):
        action.add_argument("--fast", action="store_true", help="compile the C99 loss with cc")
    for action in (imp, train, export, rebuild):
        action.add_argument("-o", "--out", required=True, type=Path)
    for action in (run, demo, rebuild):
        action.add_argument(
            "--backend", choices=["scalar", "mujoco", "torch"], default="scalar"
        )
        action.add_argument("--csv", type=Path, help="write a timestamped comparison trace")


def run(a, write_csv):
    if a.operation == "fetch":
        print(fetch(a.archive))
    elif a.operation == "import":
        if a.source.suffix.lower() == ".csv":
            if not a.rig:
                raise ValueError("CSV requires --rig")
            r = import_csv(a.source, Rig(**json.loads(a.rig.read_bytes())), a.family)
        else:
            r = import_raw(a.source)
        r.save(a.out)
        print(f"{len(r)} samples, {r.duration:.3f} s")
    elif a.operation == "export":
        Model.load(a.model).export(a.out)
    elif a.operation == "fit":
        m = fit(
            map(Recording.load, a.runs),
            calibration=map(Recording.load, a.calibration),
            budget=a.budget,
            seed=a.seed,
            variant=a.variant,
            fast=a.fast,
        )
        m.export(a.out)
        print(
            json.dumps(
                dict(
                    fit_mae_rad=m.provenance["fit_mae_rad"],
                    loss_rad=m.provenance["loss_rad"],
                    uncertainty=m.payload()["uncertainty"],
                )
            )
        )
    else:
        if a.operation == "replay":
            model, r = Model.load(a.model), Recording.load(a.run)
        elif a.operation == "demo":
            model, r = example()
            if a.limited:
                model = sweep_candidate()
        else:
            original = sweep_candidate() if a.limited else release_model()
            refit(original, a.archive, fast=a.fast).export(a.out)
            model = Model.load(a.out)
            _, r = example()
        y = replay(model, r, a.backend)
        stats = score(model, r, y)
        used = model.provenance.get("fit", []) + model.provenance.get("calibration", [])
        stats.update(
            axis="st3025",
            backend=a.backend,
            variant=model.provenance.get("variant"),
            source_sha256=r.source_sha256,
            outside_fit_envelope=model.outside_fit(r),
            used_for_fit_or_calibration=any(
                row["source_sha256"] == r.source_sha256 for row in used
            ),
        )
        if a.operation == "refit":
            ship = replay(original, r)
            stats.update(
                fitted_runs=len(model.provenance["fit"]),
                calibration_runs=len(model.provenance["calibration"]),
                parameters_match=model.params == original.params,
                max_abs_vs_release_rad=float(max(abs(ship - y))),
                interval_max_abs_vs_release_rad=float(
                    max(abs(original.radii(r, ship) - model.radii(r, y)))
                ),
            )
        if a.csv:
            write_csv(a.csv, r, y, model.radii(r, y))
        print(json.dumps(stats, indent=2, allow_nan=False))
