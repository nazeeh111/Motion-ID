"""Fit one ST3025 calibration at a time. Never open held-out trajectories."""

import argparse
import platform
import resource
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id.records import digest
from motion_id.st3025 import fit

from ..common import Measure
from ..upgrade.study import save, threads
from .plan import SHA, URL
from .study import BUDGET, METHODS, PLAN_SHA, Study, inventory, paths, verify


def children():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def run(study, root, method):
    path, rec = paths(root, method)
    if path.exists() or rec.exists():
        raise FileExistsError("Choose an empty calibration destination")
    limits = threads()
    train = study.development("fit")
    cal = study.development("calibration")
    source = {x.source_sha256: study.index[x.source_sha256]["member"] for x in (*train, *cal)}
    before = children()
    with Measure() as clock:
        m = fit(train, calibration=cal, budget=BUDGET, seed=42, variant=method, fast=True)
    child = children() - before
    m = replace(
        m,
        provenance={
            **m.provenance,
            "plan_sha256": PLAN_SHA,
            "source_release": URL,
            "archive_sha256": SHA,
            "raw_members": source,
        },
    )
    save(path, m.payload())
    result = dict(
        plan_sha256=PLAN_SHA,
        method=method,
        passes=BUDGET,
        threads=limits,
        compiler_cpu_s=child,
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.system(),
        machine=platform.machine(),
        **clock.stats,
        fit=inventory(train),
        calibration=inventory(cal),
        model_sha256=digest(path.read_bytes()),
    )
    save(rec, result)
    verify(study, root, method)
    print(method, m.params, m.band, result["cpu_s"], result["wall_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    run(Study(args.archive), args.root, args.method)
