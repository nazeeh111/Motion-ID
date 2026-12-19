"""Audit published scores, selection, timing and trace evidence with just NumPy."""

import argparse
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from motion_id import DT
from motion_id.records import ARCHIVE_SHA, digest

from .design import AXES, FRESH, PLAN, TEST, verified_plan
from .evaluate import LABELS
from .freeze import SEAL, loaded, sources
from .metrics import aggregate_test, paired
from .reference import THREADS
from .select import CANDIDATES, SELECTION, locked
from .study import PLAN_SHA, ROOT, read


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, name="summary", *, atol=1e-12):
    """Tolerate the final few floating-point bits, but require every field."""
    if isinstance(b, dict):
        require(isinstance(a, dict) and set(a) == set(b), f"Different keys in {name}")
        for k in b:
            close(a[k], b[k], f"{name}/{k}", atol=atol)
    elif isinstance(b, list):
        for x, y in zip(a, b, strict=True):
            close(x, y, name, atol=atol)
    elif type(b) is float:
        require(
            math.isfinite(b) and math.isclose(a, b, abs_tol=atol, rel_tol=1e-10),
            f"Different {name} ({a}, expected {b})",
        )
    else:
        require(a == b, f"Different {name} ({a}, expected {b})")


def receipts(root):
    from .pin import REVISION, SHA256

    raw = SEAL.read_bytes()
    require(digest(raw) == SHA256, "Changed seal")
    frozen = json.loads(raw)
    require(frozen["revision"] == REVISION, "Changed pre-test revision")
    require(set(frozen["code"]) == set(sources()), "Unexpected source tree")
    for name, sha in frozen["code"].items():
        require(digest(loaded(name).read_bytes()) == sha, f"Code changed at {name}")
    for name, sha in frozen["evidence"].items():
        require(digest((root / name).read_bytes()) == sha, f"Evidence changed at {name}")
    require(digest(PLAN.read_bytes()) == PLAN_SHA, "Split changed")
    plan = verified_plan()
    metadata = SimpleNamespace(rows=plan, index={r["source"]: r for r in plan})
    decisions = {k: locked(metadata, root, k)[1] for k in AXES}
    return [r for r in plan if r["role"] in TEST], decisions


def table(path, records, decisions):
    primary = {row["source"]: row for row in records}
    methods = {m: {} for m in CANDIDATES}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key, m = row.pop("source"), row.pop("method")
            target = primary[key]
            require(key not in methods[m], "Duplicate score")
            for k in LABELS:
                if k != "source":
                    require(row.pop(k) == str(target[k]), f"Mismatched {k}")
            require(0 <= float(row.pop("payload_kg")) <= 1, "Invalid payload mass")
            entry = {k: float(v) for k, v in row.items()}
            require(all(map(math.isfinite, entry.values())), "Non-finite score")
            n = int(row["n"])
            misses = int(row["missed_ticks"])
            require(n == target["ticks"] and 0 <= misses <= n, "Inconsistent sample count")
            close(entry["seconds"], n * DT)
            close(entry["coverage"], 1.0 - misses / n)
            close(entry["abs_coverage_gap"], abs(entry["coverage"] - 0.90))
            close(entry["abs_drift_rad"], abs(entry["drift_rad"]))
            close(entry["drift_rad_s"], entry["drift_rad"] / (n * DT))
            close(
                entry["interval_score_rad"], entry["width_rad"] + 20 * entry["mean_excess_rad"]
            )
            require(entry["mae_rad"] <= entry["rmse_rad"] + 1e-12, "RMSE less than MAE")
            require(entry["width_rad"] > 0, "Missing band")
            entry.update(n=n, missed_ticks=misses)
            methods[m][key] = entry
    scores = {}
    for m, data in methods.items():
        require(set(data) == set(primary), f"Incomplete scores for {m}")
        scores[m] = [data[r["source"]] for r in records]
    scores["selected"] = [
        methods[decisions[r["axis"]]["selected"]][r["source"]] for r in records
    ]
    for a, b in zip(scores["profiled"], scores["profiled-fixed"], strict=True):
        for key in ("mae_rad", "rmse_rad", "drift_rad", "final_second_mae_rad"):
            require(a[key] == b[key], "Uncertainty changed dynamics")
    return scores


def checks(folder, decisions, records, groups):
    audit = read(folder / "audit.json")
    require(
        audit["archive_sha256"] == ARCHIVE_SHA and audit["plan_sha256"] == PLAN_SHA, "Audit"
    )
    for group, scenarios in audit["sensitivity"].items():
        for k in ("runs", "mae_rad", "abs_drift_rad", "final_second_mae_rad"):
            close(scenarios["unchanged"][k], groups[group]["selected"][k], "C reference")
    width = read(folder / "equal-width.json")
    for group, report in width.items():
        for ref in ("selected", "matched"):
            for key in ("width_rad", "coverage", "interval_score_rad"):
                close(report[ref][key], groups[group][ref][key])
        for method, target in (
            ("selected_at_matched_width", "matched"),
            ("matched_at_selected_width", "selected"),
            ("flat_profile_at_selected_width", "selected"),
        ):
            close(report[method]["width_rad"], report[target]["width_rad"])
    causal = read(folder / "causality.json")
    parity = read(folder / "parity.json")
    require(causal["first_altered_command_tick"] == 620, "Intervention time changed")
    require(parity["dt_s"] == DT and parity["dtype"] == "float64", "Wrong parity task")
    require(parity["selective_reset_ids"] == [1, 3], "Missing selective resets")
    limits = dict(q_rad=1e-9, v_rad_s=1e-7, radius_rad=1e-9)
    require(parity["tolerances"] == limits, "Slack parity tolerance")
    for axis in AXES:
        runs = [r for r in records if r["axis"] == axis]
        ticks = sum(r["ticks"] for r in runs)
        p, c = parity["outputs"][axis], causal["outputs"][axis]
        require(p["model_sha256"] == decisions[axis]["model_sha256"], "Stale parity model")
        require(p["ticks"] == c["labels_replaced_per_method"] == ticks, "Missing samples")
        require(p["runs"] == c["trajectory_count"] == len(runs), "Missing runs")
        require(set(c["methods"]) == set(CANDIDATES), "Incomplete interventions")
        for stats in c["methods"].values():
            for key in (
                "unchanged_after_label_replacement",
                "unchanged_prefixes",
                "changed_suffixes",
            ):
                require(stats[key] == len(runs), "Causality check failed")
        require(
            set(p["maxima"]) == {"eager", "fused", "restored_eager", "restored_fused"},
            "Backend missing",
        )
        for measured in p["maxima"].values():
            for k, bound in limits.items():
                require(0 <= measured[k] <= bound, "Parity tolerance exceeded")


def verify(root, *, full=True):
    # Only read stored evidence. These settings are used for the expected
    # benchmark metadata and do not claim this audit measured CPU time.
    os.environ.update(dict.fromkeys(THREADS, "1"))
    records, decisions = receipts(root)
    counts = Counter(r["role"] for r in records if r["axis"] in FRESH)
    require(counts == {"sweep": 47, "family": 61, "gain": 61}, "Wrong fresh population")
    folder = root / "results/v02"
    summary = read(folder / "summary.json")
    path = folder / "trajectories.csv"
    require(summary["plan_sha256"] == PLAN_SHA, "Plan digest")
    require(summary["trajectories_sha256"] == digest(path.read_bytes()), "CSV digest")
    require(
        summary["selection_sha256"] == digest((root / SELECTION).read_bytes()),
        "Selection digest",
    )
    require(summary["methods"] == list(CANDIDATES), "Method set")
    require(
        summary["devices"] == {k: v["selected"] for k, v in decisions.items()},
        "Selection changed",
    )
    data = table(path, records, decisions)
    groups = aggregate_test(records, data)
    close(summary["groups"], groups)
    close(
        read(folder / "paired.json"),
        {k: paired(records, data, k) for k in ("matched", "legacy")},
    )
    if full:
        checks(folder, decisions, records, groups)
    print(f"Verified {len(records)} recordings × {len(CANDIDATES)} predictors")
    for m in ("matched", "selected"):
        drift = groups["fresh-sweep"][m]["abs_drift_rad"]
        all_runs = groups["fresh"][m]
        print(
            f"{m:>10}   sweep endpoint {1e3 * drift:.2f} mrad   "
            f"coverage {100 * all_runs['coverage']:.2f}%   "
            f"interval score {1000 * all_runs['interval_score_rad']:.2f} mrad"
        )
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", nargs="?", type=Path, default=ROOT)
    p.add_argument("--scores-only", action="store_true")
    args = p.parse_args()
    verify(args.destination, full=not args.scores_only)
