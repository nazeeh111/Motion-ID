"""Reproduce the 0.1 hip sensitivity that motivated the speed-dependent curve."""

import argparse
import json
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id import Model, import_md300, replay, score
from motion_id.records import ARCHIVE_SHA, digest

from .study import ROOT, save


def rescale(p, ceiling):
    # Preserve the small-signal gains and back-EMF damping with a changed cap.
    ratio = p.stall_nm / ceiling
    return replace(
        p,
        stall_nm=ceiling,
        kp_ratio=p.kp_ratio * ratio,
        derivative_s_rad=p.derivative_s_rad * ratio,
        emf_s_rad=p.emf_s_rad * ratio,
    )


def run(archive, root):
    if digest(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("Different release archive")
    original = ROOT / "models/md300-hip.json"
    model = Model.load(original)
    which = ("validation", "sin_time_square")
    history = json.loads((ROOT / "bench/split.json").read_bytes())
    results = {}
    with zipfile.ZipFile(archive) as z:
        for group in which:
            runs = []
            for row in history:
                if row["role"] != group:
                    continue
                if not row["member"].startswith("md300_logs/id_2/raw/"):
                    raise ValueError("Only the original hip experiment is relevant")
                r = import_md300(z.read(row["member"]))
                if r.source_sha256 != row["raw"]:
                    raise ValueError("Legacy source mismatch")
                runs.append(r)
            heavy = np.array([r.rig.inertia for r in runs])
            stats = {}
            for label, plant in (
                ("v01", model),
                ("stall_0.72", replace(model, params=rescale(model.params, 0.720))),
            ):
                rows = [score(r, replay(plant, r)) for r in runs]
                endpoint = np.array([s["abs_drift_rad"] for s in rows])
                stats[label] = dict(
                    stall_nm=plant.params.stall_nm,
                    runs=len(rows),
                    mae_rad=float(np.mean([s["mae_rad"] for s in rows])),
                    mean_abs_drift_rad=float(endpoint.mean()),
                    heaviest_inertia_kg_m2=float(heavy.max()),
                    heaviest_count=int((heavy == heavy.max()).sum()),
                    heaviest_share_of_absolute_endpoint=float(
                        endpoint[heavy == heavy.max()].sum() / endpoint.sum()
                    ),
                )
            results[group] = stats
    save(
        root / "results/v02/motivation.json",
        dict(
            archive_sha256=ARCHIVE_SHA,
            model_sha256=digest(original.read_bytes()),
            groups=results,
        ),
    )
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    run(a.archive, a.destination)
