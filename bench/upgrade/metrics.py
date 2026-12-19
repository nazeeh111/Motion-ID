"""Per-recording metrics, paired summaries and cluster sensitivity."""

import math
from collections import defaultdict

import numpy as np

from motion_id import score
from motion_id.intervals import radii

from .design import AXES, FRESH, TEST


def measured(r, y, band):
    stats = score(r, y, band)
    if y[0] != r.position[0]:
        raise ValueError("Different initial pose")
    w = radii(band, r, y)[1:]
    e = np.abs((y - r.position)[1:])
    outside = np.maximum(e - w, 0.0)
    hits = e <= w
    stats.update(
        interval_score_rad=float(np.mean(2 * w + 20 * outside)),
        abs_coverage_gap=float(abs(hits.mean() - 0.9)),
        missed_ticks=int(np.sum(~hits)),
        max_abs_rad=float(np.max(e)),
        p95_abs_rad=float(np.quantile(e, 0.95)),
        final_second_coverage=float(hits[-200:].mean()),
        final_width_rad=float(2 * w[-1]),
        mean_excess_rad=float(outside.mean()),
    )
    if not all(math.isfinite(v) for v in stats.values()):
        raise ValueError("Nonfinite score")
    return stats


def aggregate(rows):
    if not rows:
        raise ValueError("No rows selected")
    out = {
        k: float(np.mean([r[k] for r in rows]))
        for k in rows[0]
        if k not in ("n", "seconds", "missed_ticks")
    }
    out.update(
        runs=len(rows),
        ticks=sum(r["n"] for r in rows),
        seconds=sum(r["n"] for r in rows) * 0.005,
        missed_ticks=sum(r["missed_ticks"] for r in rows),
        gap=abs(out["coverage"] - 0.90),
        median_mae_rad=float(np.median([r["mae_rad"] for r in rows])),
        median_endpoint_rad=float(np.median([r["abs_drift_rad"] for r in rows])),
        worst_endpoint_rad=max(r["abs_drift_rad"] for r in rows),
        worst_mae_rad=max(r["mae_rad"] for r in rows),
    )
    return out


def groups(inventory):
    out = defaultdict(list)
    for i, row in enumerate(inventory):
        axis, part = row["axis"], row["role"]
        for scope in (axis, "fresh") if axis in FRESH else (axis,):
            out[scope].append(i)
            out[scope + "-" + part].append(i)
            if part == "sweep":
                out[f"{scope}-sweep-kp{row['kp']}"].append(i)
                if row["rank"] >= 6:
                    out[scope + "-sweep-heavy"].append(i)
    for key in (*AXES, "fresh"):
        if sum(len(out[key + "-" + r]) for r in TEST) != len(out[key]):
            raise ValueError("Bad group membership")
    return dict(out)


def aggregate_test(inventory, values):
    return {
        key: {m: aggregate([rows[i] for i in idx]) for m, rows in values.items()}
        for key, idx in groups(inventory).items()
    }


def paired(inventory, values, baseline, *, seed=42):
    """Describe load-cell sensitivity within each output. Keep pairs together."""
    report = {}
    for key, idx in groups(inventory).items():
        if key not in (
            "fresh",
            "fresh-sweep",
            "side",
            "side-sweep",
            "knee",
            "knee-sweep",
            "hip",
            "hip-sweep",
            "fresh-family",
            "fresh-gain",
        ):
            continue
        clusters = sorted({(inventory[i]["axis"], inventory[i]["cell"]) for i in idx})
        cells = [
            [i for i in idx if (inventory[i]["axis"], inventory[i]["cell"]) == k]
            for k in clusters
        ]
        rng = np.random.default_rng(seed)
        strata = [
            [j for j, (axis, _) in enumerate(clusters) if axis == group] for group in AXES
        ]
        draws = np.hstack([rng.choice(a, (5000, len(a))) for a in strata if a])
        counts = np.array([len(c) for c in cells])
        denom = counts[draws].sum(axis=1)
        metrics = {}
        for field in (
            "abs_drift_rad",
            "final_second_mae_rad",
            "mae_rad",
            "interval_score_rad",
            "coverage",
            "gap",
            "width_rad",
            "abs_coverage_gap",
        ):
            items = []
            for name in ("selected", baseline):
                v = np.array([r["coverage" if field == "gap" else field] for r in values[name]])
                sums = np.array([v[c].sum() for c in cells])
                mean = v[idx].mean()
                boot = sums[draws].sum(axis=1) / denom
                omitted = (sums.sum() - sums) / (counts.sum() - counts)
                if field == "gap":
                    mean, boot, omitted = abs(mean - 0.9), abs(boot - 0.9), abs(omitted - 0.9)
                items.append((v[idx], mean, boot, omitted))
            diff = items[0][0] - items[1][0]
            leave = items[0][3] - items[1][3]
            metrics[field] = dict(
                difference=float(items[0][1] - items[1][1]),
                resample_95_range=np.quantile(
                    items[0][2] - items[1][2], [0.025, 0.975]
                ).tolist(),
                leave_one_cell_range=[float(min(leave)), float(max(leave))],
            )
            if field not in ("coverage", "gap", "width_rad"):
                metrics[field].update(
                    wins=int((diff < 0).sum()),
                    ties=int((diff == 0).sum()),
                    losses=int((diff > 0).sum()),
                )
        report[key] = dict(runs=len(idx), cells=len(cells), metrics=metrics)
    return report


def equal_width(trajectories):
    """Use only predicted widths to scale. Never feed this diagnostic back."""
    output = {}
    for name, idx in groups([t["row"] for t in trajectories]).items():
        if name not in (
            "fresh",
            "fresh-sweep",
            "fresh-family",
            "fresh-gain",
            "side",
            "knee",
            "hip",
        ):
            continue

        def summary(method, ratio, idx=idx):
            vals = []
            for i in idx:
                row = trajectories[i]
                y, w = row[method]
                w = w[1:] * ratio
                err = abs(y[1:] - row["position"][1:])
                vals.append(
                    [
                        2 * w.mean(),
                        np.mean(err <= w),
                        np.mean(2 * w + 20 * np.maximum(err - w, 0)),
                    ]
                )
            mean = np.mean(vals, axis=0)
            return dict(
                width_rad=float(mean[0]),
                coverage=float(mean[1]),
                interval_score_rad=float(mean[2]),
                multiplier=float(ratio),
            )

        a = summary("matched", 1.0)
        b = summary("selected", 1.0)
        flat = summary("profiled-fixed", 1.0)
        if min(a["width_rad"], b["width_rad"], flat["width_rad"]) <= 0:
            raise ValueError("Zero width")
        output[name] = dict(
            matched=a,
            selected=b,
            selected_at_matched_width=summary("selected", a["width_rad"] / b["width_rad"]),
            matched_at_selected_width=summary("matched", b["width_rad"] / a["width_rad"]),
            flat_profile_at_selected_width=summary(
                "profiled-fixed", b["width_rad"] / flat["width_rad"]
            ),
        )
    return output
