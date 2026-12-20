"""Verify published ST3025 decisions and scores offline, optionally from every trace."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

import numpy as np

from motion_id.records import digest
from motion_id.st3025 import Model, Recording, replay, score

from ..upgrade.freeze import loaded
from ..upgrade.study import read
from ..upgrade.verify import close, require
from .comparison import ALL, criteria, summarize
from .pin import REVISION, SHA256
from .plan import PLAN, PRIMARY, TEST, check
from .select import DECISION, check_choice
from .study import PLAN_SHA, ROOT, paths

REPORT = "results/st3025"
FIELDS = ("source", "member", "role", "family", "rank", "kp", "voltage_v", "inertia_kg_m2")


def numeric(y, w, q):
    """Reconstruct a score directly from trace arrays (SI units)."""
    require(len(y) == len(q) == len(w) and y[0] == q[0], "Wrong initial angle or length")
    require(np.isfinite([y, w, q]).all() and np.all(w >= 0), "Invalid samples")
    d = y[1:] - q[1:]
    err, width = np.abs(d), w[1:]
    hit = err <= width
    values = dict(
        n=len(d),
        seconds=len(d) * 0.005,
        mae_rad=err.mean(),
        rmse_rad=np.sqrt(np.mean(d * d)),
        drift_rad=d[-1],
        drift_rad_s=d[-1] / (len(d) * 0.005),
        abs_drift_rad=err[-1],
        final_second_mae_rad=err[-200:].mean(),
        final_second_coverage=hit[-200:].mean(),
        coverage=hit.mean(),
        abs_coverage_gap=abs(hit.mean() - 0.9),
        width_rad=width.mean() * 2,
        missed_ticks=int((~hit).sum()),
        max_abs_rad=err.max(),
        interval_score_rad=(2 * width + 20 * np.maximum(err - width, 0)).mean(),
    )
    for k in (1, 20, 100, 200, 600, 1000):
        if k <= len(d):
            values[f"abs_{k}_steps_rad"] = err[k - 1]
            values[f"mae_through_{k}_rad"] = err[:k].mean()
    return {k: (v if type(v) is int else float(v)) for k, v in values.items()}


def records(root, rows, report):
    path = root / REPORT / "trajectories.csv"
    require(digest(path.read_bytes()) == report["trajectories_sha256"], "Different CSV")
    table = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for m in ALL:
            table[m] = []
            for row in rows:
                r = next(reader)
                require(r.pop("method") == m, "Missing method")
                for k in FIELDS:
                    require(r.pop(k) == str(row[k]), f"Changed recording or metadata {k}")
                v = {
                    k: (int(x) if k in ("n", "missed_ticks") else float(x))
                    for k, x in r.items()
                }
                n = row["ticks"]
                require(v["n"] == n and v["seconds"] == 0.005 * n, "Tick mismatch")
                require(all(map(math.isfinite, v.values())), "Nonfinite value")
                close(v["coverage"], 1 - v["missed_ticks"] / n, "Coverage")
                close(v["abs_coverage_gap"], abs(v["coverage"] - 0.9), "Coverage error")
                close(v["abs_drift_rad"], abs(v["drift_rad"]), "Endpoint")
                require(
                    0 <= v["coverage"] <= 1
                    and 0 <= v["width_rad"] <= v["interval_score_rad"] + 1e-12,
                    "Invalid interval",
                )
                table[m].append(v)
        require(next(reader, None) is None, "Extra rows")
    return table


def traces(root, rows, table, report):
    from types import SimpleNamespace

    from .check_validation import modes
    from .evaluate import resample, score_width

    inputs, errors, ys, ws = (
        [],
        {"limited": [], "bam-m3": []},
        {k: [] for k in ALL},
        {k: [] for k in ALL},
    )
    for i, row in enumerate(rows):
        with np.load(
            root / "local/st3025-traces" / (row["source"] + ".npz"), allow_pickle=False
        ) as z:
            q = z["measured"]
            bit = z["enabled"]
            require(len(q) == len(z["goal"]) == len(bit) == row["ticks"] + 1, "Dropped ticks")
            require(bit.dtype == bool and np.isfinite(z["goal"]).all(), "Invalid input")
            inputs.append(SimpleNamespace(enabled=bit, position=q))
            for m in ALL:
                y, w = z[m], z[m + "_radius"]
                close(numeric(y, w, q), table[m][i], m)
                ys[m].append(y)
                ws[m].append(w)
                if m in errors:
                    errors[m].append((abs(y[1:] - q[1:]), w[1:]))
    for group in ("all", *PRIMARY, "passive"):
        ii = [
            i
            for i, r in enumerate(rows)
            if (r["role"] in PRIMARY if group == "all" else r["role"] == group)
        ]
        for m in ALL:
            calc = modes(
                [inputs[j] for j in ii], [ys[m][j] for j in ii], [ws[m][j] for j in ii]
            )
            close(calc, report["modes"][m][group], group)
    close(resample(rows, table), report["paired"], "Paired comparisons")
    close(score_width(rows, errors), report["equal_width"], "Width sensitivity")


def deployed(root, retained, rows, table):
    directory = root / "src/motion_id/st3025/assets"
    model = directory / "model.json"
    require(
        model.read_bytes() == paths(root, retained)[0].read_bytes(), "Different deployed model"
    )
    r = Recording.load(directory / "sweep.json")
    (i,) = [
        i
        for i, t in enumerate(rows)
        if t["role"] == "sweep" and t["rank"] == 5 and t["kp"] == 8
    ]
    m = Model.load(model)
    require(
        r.source_sha256 == rows[i]["source"]
        and r.source_sha256 not in m.provenance["raw_members"],
        "Different example or in-sample example",
    )
    y = replay(m, r)
    close(
        numeric(y, m.radii(r, y), r.position), table[retained][i], "Bundled sweep", atol=1e-10
    )
    return score(m, r, y)


def verify(root=ROOT, *, check_traces=False, check_package=True, full=True):
    manifest = Path(__file__).with_name("frozen.json")
    require(
        digest(manifest.read_bytes()) == SHA256 and digest(PLAN.read_bytes()) == PLAN_SHA,
        "Changed pin or plan",
    )
    evidence = read(manifest)
    require(evidence["revision"] == REVISION, "Changed revision")
    for name, key in evidence["code"].items():
        require(digest(loaded(name).read_bytes()) == key, "Different source " + name)
    for name, key in evidence["evidence"].items():
        require(digest((root / name).read_bytes()) == key, "Different evidence " + name)
    rows = [t for t in check(read(PLAN)) if t["role"] in TEST]
    require(
        len(rows) == 84 and sum(t["role"] in PRIMARY for t in rows) == 57, "Wrong partition"
    )
    report = read(root / REPORT / "summary.json")
    require(
        report["plan_sha256"] == PLAN_SHA
        and report["selection_sha256"] == evidence["evidence"][DECISION],
        "Different study",
    )
    require(
        report["methods"] == list(ALL)
        and report["primary_runs"] == 57
        and report["passive_runs"] == 27,
        "Wrong scope",
    )
    decision = read(root / DECISION)
    train = read(root / REPORT / "training.json")
    blocks = [b["measurements"] for b in train["blocks"]]
    ratio = median(b["limited"]["cpu_s"] / b["bam-m3"]["cpu_s"] for b in blocks)
    require(
        len(blocks) == 24 and train["samples_per_arm"] == 24 * 20480, "Wrong runtime workload"
    )
    close(ratio, train["limited_over"]["bam-m3"]["cpu_s"]["median"])
    winner = check_choice(decision, ratio <= 1.05)
    table = records(root, rows, report)
    groups = summarize(rows, table)
    close(groups, report["groups"], "ST3025 groups")
    gates = criteria(groups, ratio <= 1.05)
    close(gates, report["qualification"])
    choice = winner if all(gates.values()) else "bam-m3"
    require(choice == report["retained"], "Wrong retained arm")
    ticks = sum(r["ticks"] for r in rows)
    for name in ALL:
        close(
            report["interventions"][name],
            dict(
                labels_replaced=ticks,
                unchanged_after_replacement=84,
                unchanged_prefix=84,
                changed_suffix=84,
                first_altered_command=620,
            ),
        )
        expected = (
            {"c", "bam"}
            if name in ("bam-m3", "weighted-m3")
            else {"c"}
            if name == "limited"
            else set()
        )
        maxima = report["upstream_and_c_maxima_rad"][name]
        require(
            set(maxima) == expected and all(0 <= v < 1e-9 for v in maxima.values()),
            "Reference mismatch",
        )
        for g in ("all", *PRIMARY, "passive"):
            modes = report["modes"][name][g]
            close(modes["all"]["coverage"], groups[g][name]["coverage"])
            for field in ("ticks", "hits", "mass"):
                close(modes["powered"][field] + modes["disabled"][field], modes["all"][field])
    if full:
        parity = read(root / REPORT / "parity.json")
        require(
            parity["selective_resets"] == [0, 2]
            and parity["hold"] == 4
            and parity["dt_s"] == 0.005,
            "Wrong state test",
        )
        for name in ("bam-m3", "limited"):
            p = parity["models"][name]
            require(
                p["model_sha256"] == digest(paths(root, name)[0].read_bytes())
                and p["ticks"] == ticks
                and p["runs"] == 84,
                "Inconsistent backend workload",
            )
            for case in ("eager", "fused", "restored_eager", "restored_fused"):
                for k, limit in dict(q_rad=1e-9, v_rad_s=1e-7, radius_rad=1e-9).items():
                    require(0 <= p["maxima"][case][k] <= limit, "Backend divergence")
    if check_traces:
        traces(root, rows, table, report)
    if check_package:
        deployed(root, choice, rows, table)
    print(
        "Verified ST3025",
        len(rows),
        "runs ×",
        len(ALL),
        "methods.",
        ticks,
        "ticks per method.",
        choice,
        gates,
    )
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", default=ROOT, type=Path)
    p.add_argument("--traces", action="store_true")
    args = p.parse_args()
    verify(args.root, check_traces=args.traces)
