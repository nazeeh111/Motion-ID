"""Audit timestamp and load assumptions against all raw and processed input pairs."""

import argparse
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from motion_id import DT, import_md300
from motion_id.records import ARCHIVE_SHA, G, digest, encode

from .common import RESULTS, dump, read


def describe(seq):
    x = np.array(seq)
    return dict(
        min=float(x.min()),
        median=float(np.median(x)),
        p99=float(np.quantile(x, 0.99)),
        max=float(x.max()),
    )


def audit(archive):
    if digest(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("Unexpected archive")
    manifest = read(Path(__file__).with_name("split.json"))
    durations, starts, periods, ages, tails, vel0 = [], [], [], [], [], []
    inertia_err, gravity_err = [], []
    source_count = 0
    cells = {}
    configs = {}
    with zipfile.ZipFile(archive) as z:
        for item in manifest:
            raw = z.read(item["member"])
            doc = json.loads(raw)
            r = import_md300(raw)
            if digest(encode(r.payload())) != item["grid"] or digest(raw) != item["raw"]:
                raise ValueError("Split no longer matches raw source")
            cell = (item["rig"], r.family, r.rig.kp)
            if cells.setdefault(cell, item["role"]) != item["role"]:
                raise ValueError("Replicates split across groups")
            e = doc["entries"]
            t = np.array([a["timestamp"] for a in e])
            source_count += len(t)
            starts.append(t[0])
            vel0.append(abs(e[0]["speed"]))
            t -= t[0]
            periods.extend(np.diff(t))
            grid = np.arange(len(r)) * DT
            ages.extend(grid - t[np.searchsorted(t, grid, side="right") - 1])
            durations.append(t[-1])
            tails.append(t[-1] - r.duration)
            # Independent publisher conversion to an equivalent point/rod load.
            proc = json.loads(z.read(item["member"].replace("/raw/", "/processed/")))
            inertia = (proc["mass"] + proc["arm_mass"] / 3) * proc["length"] ** 2
            amp = (proc["mass"] + proc["arm_mass"] / 2) * proc["length"] * G
            if r.rig.inertia:
                inertia_err.append(abs(inertia - r.rig.inertia))
                gravity_err.append(abs(amp - r.rig.gravity))
                if not math.isclose(inertia, r.rig.inertia, abs_tol=1e-12) or not math.isclose(
                    amp, r.rig.gravity, abs_tol=1e-12
                ):
                    raise ValueError("Processed load inconsistent with geometry")
            cfg = configs.setdefault(
                item["rig"],
                {
                    "module": r.module,
                    "zero_dd": doc["zero_dd"],
                    "arm_m": r.rig.arm_length,
                    "arm_kg": r.rig.arm_mass,
                    "payload_kg": r.rig.payload_mass,
                    "payload_offset_m": r.rig.payload_offset,
                    "payload_inertia_kg_m2": r.rig.payload_inertia,
                    "gravity_Nm": r.rig.gravity,
                    "inertia_kg_m2": r.rig.inertia,
                    "runs": 0,
                },
            )
            cfg["runs"] += 1
    if min(periods) <= 0 or max(periods) > 0.01 or max(tails) >= DT:
        raise ValueError("Timing checks failed")
    stats = dict(
        archive_sha256=ARCHIVE_SHA,
        roles=Counter(row["role"] for row in manifest),
        raw_samples=source_count,
        raw_duration_s=sum(durations),
        first_timestamp_s=describe(starts),
        raw_period_s=describe(periods),
        grid_input_age_s=describe(ages),
        tail_s=describe(tails),
        grid_duration_s=sum((row["n"] - 1) * DT for row in manifest),
        initial_abs_reported_speed_rad_s=describe(vel0),
        rig_settings=configs,
        unique_protocol_cells=len(cells),
        nonempty_load_max_inertia_diff=max(inertia_err),
        nonempty_load_max_gravity_diff=max(gravity_err),
    )
    dump(RESULTS / "audit.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), indent=2))
