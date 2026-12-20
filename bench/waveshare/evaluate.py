"""Score the reserved ST3025 recordings after checking the public decision."""

import argparse
import csv
import io
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id.records import digest

from ..upgrade.examples import write
from ..upgrade.study import read, save, threads
from .check_validation import modes
from .comparison import ALL, criteria, load, measured, predict, summarize
from .freeze import verify_seal
from .plan import PRIMARY
from .select import DECISION, check_choice, eligibility
from .study import PLAN_SHA, Study

LABELS = ("source", "member", "role", "family", "rank", "kp", "voltage_v", "inertia_kg_m2")
INTERVENTION = 620


def resample(rows, values, *, seed=42):
    """Retain all responses on a load together and keep the paired estimators together."""
    results = {}
    for part in ("all", "sweep", "family", "gain", "passive"):
        idx = [
            i
            for i, r in enumerate(rows)
            if (r["role"] in PRIMARY if part == "all" else r["role"] == part)
        ]
        cells = sorted({rows[i]["rank"] for i in idx})
        units = [[j for j in idx if rows[j]["rank"] == k] for k in cells]
        picks = np.random.default_rng(seed).integers(0, len(units), size=(5000, len(units)))
        sizes = np.array([len(g) for g in units])
        n = sizes[picks].sum(1)
        report = {}
        for field in (
            "abs_drift_rad",
            "mae_rad",
            "final_second_mae_rad",
            "coverage",
            "gap",
            "interval_score_rad",
            "width_rad",
            "abs_coverage_gap",
        ):
            measures = []
            for method in ("limited", "bam-m3"):
                metric = "coverage" if field == "gap" else field
                x = np.asarray([record[metric] for record in values[method]])
                total = np.array([x[g].sum() for g in units])
                boot = total[picks].sum(1) / n
                mean = x[idx].mean()
                omitted = (total.sum() - total) / (sizes.sum() - sizes)
                if field == "gap":
                    mean, boot, omitted = abs(mean - 0.9), abs(boot - 0.9), abs(omitted - 0.9)
                measures.append((x[idx], mean, boot, omitted))
            a, b = measures
            leave = a[3] - b[3]
            d = dict(
                difference=float(a[1] - b[1]),
                central_95=np.quantile(a[2] - b[2], [0.025, 0.975]).tolist(),
                remove_one_load=[float(min(leave)), float(max(leave))],
            )
            if field not in ("gap", "coverage", "width_rad"):
                d.update(
                    wins=int((a[0] < b[0]).sum()),
                    ties=int((a[0] == b[0]).sum()),
                    losses=int((a[0] > b[0]).sum()),
                )
            report[field] = d
        results[part] = dict(metrics=report, runs=len(idx), loads=len(units))
    return results


def intervene(subjects, name, runs, y, w):
    hidden = [
        replace(r, position=np.r_[r.position[0], np.where(r.position[1:] >= 0.0, -1.0, 1.0)])
        for r in runs
    ]
    altered = []
    start = INTERVENTION
    for r in hidden:
        u = r.command.copy()
        u[start:] = np.where(u[start:] >= 0.0, -0.6, 0.6)
        on = r.enabled.copy()
        on[start:] = True
        altered.append(replace(r, command=u, enabled=on))
    yh, wh, _ = predict(name, subjects, hidden)
    yf, wf, _ = predict(name, subjects, altered)
    for a, b, c, d, e, f in zip(y, w, yh, wh, yf, wf, strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        np.testing.assert_array_equal(a[: start + 1], e[: start + 1])
        np.testing.assert_array_equal(b[: start + 1], f[: start + 1])
        if np.array_equal(a[start + 1 :], e[start + 1 :]):
            raise AssertionError("No response to an intervention")
    return dict(
        labels_replaced=sum(len(r) - 1 for r in runs),
        unchanged_after_replacement=len(runs),
        unchanged_prefix=len(runs),
        changed_suffix=len(runs),
        first_altered_command=start,
    )


def score_width(rows, methods):
    """Scale by test-predicted widths only as a diagnostic."""
    result = {}
    for name in ("all", "sweep"):
        ids = [
            i
            for i, x in enumerate(rows)
            if (x["role"] in PRIMARY if name == "all" else x["role"] == "sweep")
        ]

        def summarize_width(m, ratio, ids=ids):
            out = []
            for i in ids:
                err, w = methods[m][i]
                width = ratio * w
                out.append(
                    (
                        2 * width.mean(),
                        (err <= width).mean(),
                        np.mean(2 * width + 20 * np.maximum(err - width, 0)),
                    )
                )
            x = np.mean(out, axis=0)
            return dict(
                width_rad=float(x[0]),
                coverage=float(x[1]),
                interval_score_rad=float(x[2]),
                multiplier=float(ratio),
            )

        a, b = summarize_width("bam-m3", 1.0), summarize_width("limited", 1.0)
        result[name] = dict(
            m3=a,
            limited=b,
            limited_at_m3_width=summarize_width("limited", a["width_rad"] / b["width_rad"]),
            m3_at_limited_width=summarize_width("bam-m3", b["width_rad"] / a["width_rad"]),
        )
    return result


def run(study, root, *, traces=False):
    threads()
    verified = verify_seal(root)
    subjects = load(study, root)
    decision = read(root / DECISION)
    timing, files = eligibility(study, root)
    check_choice(decision, timing)
    if files != decision["files"]:
        raise ValueError("Changed development evidence")
    runs = study.testing(root)
    rows = [study.index[r.source_sha256] for r in runs]
    if len(rows) != 84 or sum(r["role"] in PRIMARY for r in rows) != 57:
        raise ValueError("Missing test recordings")
    output = [dict(measured=r.position, goal=r.command, enabled=r.enabled) for r in runs]
    vals, checks, interventions, errors = {}, {}, {}, {}
    complete = []
    mode_diagnostics = {}
    for name in ALL:
        y, w, checks[name] = predict(name, subjects, runs, crosscheck=True)
        vals[name] = []
        for i, (r, p, band) in enumerate(zip(runs, y, w, strict=True)):
            metric = measured(subjects[name], name, r, p, band)
            vals[name].append(metric)
            complete.append(dict(method=name, **{k: rows[i][k] for k in LABELS}, **metric))
            if traces:
                output[i][name] = p
                output[i][name + "_radius"] = band
        mode_diagnostics[name] = {}
        for part in ("all", "sweep", "family", "gain", "passive"):
            idx = [
                i
                for i, r in enumerate(rows)
                if (r["role"] in PRIMARY if part == "all" else r["role"] == part)
            ]
            mode_diagnostics[name][part] = modes(
                [runs[i] for i in idx], [y[i] for i in idx], [w[i] for i in idx]
            )
        if name in ("limited", "bam-m3"):
            errors[name] = [
                (abs(p[1:] - r.position[1:]), b[1:]) for p, r, b in zip(y, runs, w, strict=True)
            ]
        interventions[name] = intervene(subjects, name, runs, y, w)
        print(name, "complete replays and interventions", len(runs), flush=True)
    if verify_seal(root) != verified:
        raise ValueError("Inputs changed during evaluation")
    groups = summarize(rows, vals)
    outcome = criteria(groups, timing)
    retained = (
        "limited"
        if decision["validation_choice"] == "limited" and all(outcome.values())
        else "bam-m3"
    )
    report = root / "results/st3025"
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(complete[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(complete)
    data = table.getvalue().encode()
    write(report / "trajectories.csv", data)
    save(
        report / "summary.json",
        dict(
            selection_sha256=digest((root / DECISION).read_bytes()),
            plan_sha256=PLAN_SHA,
            trajectories_sha256=digest(data),
            groups=groups,
            methods=list(ALL),
            qualification=outcome,
            retained=retained,
            primary_runs=57,
            passive_runs=27,
            upstream_and_c_maxima_rad=checks,
            interventions=interventions,
            modes=mode_diagnostics,
            paired=resample(rows, vals),
            equal_width=score_width(rows, errors),
        ),
    )
    print("ST3025", outcome, retained, flush=True)
    if traces:
        folder = root / "local/st3025-traces"
        folder.mkdir(parents=True, exist_ok=True)
        for row, item in zip(rows, output, strict=True):
            path = folder / (row["source"] + ".npz")
            if path.exists():
                with np.load(path, allow_pickle=False) as previous:
                    if not all(np.array_equal(v, previous[k]) for k, v in item.items()):
                        raise ValueError("Changed local trace")
            else:
                with path.open("xb") as stream:
                    np.savez_compressed(stream, **item)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--traces", action="store_true")
    opts = p.parse_args()
    run(Study(opts.archive), opts.destination, traces=opts.traces)
