"""Record all development evidence before evaluating the reserved ST3025 logs."""

import argparse
from pathlib import Path

from motion_id.records import digest
from motion_id.st3025.fit import provenance

from ..upgrade.study import read, save, threads
from .comparison import ALL, criteria, load, measured, predict, summarize
from .study import METHODS, PLAN_SHA, Study, inventory, paths, verify

DECISION = "results/st3025/selection.json"


def eligibility(study, root):
    from .timing import examine

    files = []
    digests = {}
    for k in ALL:
        files.extend(paths(root, k))
    for k in METHODS:
        _, report = verify(study, root, k)
        digests[k] = report["model_sha256"]
    for k in (None, *METHODS):
        suffix = "" if k is None else "-" + k
        path = root / f"results/st3025/training{suffix}.json"
        files.append(path)
        passed = examine(read(path), digests, k)
        if k is None:
            eligible = passed
    return eligible, {p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in files}


def check_choice(decision, timing):
    gates = criteria(decision["groups"], timing)
    choice = "limited" if all(gates.values()) else "bam-m3"
    if decision["qualification"] != gates or decision["validation_choice"] != choice:
        raise ValueError("Validation choice or qualification contradicts the evidence")
    return choice


def select(study, root):
    threads()
    subjects = load(study, root)
    for role in ("fit", "calibration"):
        records = study.development(role)
        expected = provenance(records)
        for k in METHODS:
            if subjects[k].provenance[role] != expected or verify(study, root, k)[1][
                role
            ] != inventory(records):
                raise ValueError("Different training observations")
    passed, files = eligibility(study, root)
    runs = study.development("validation")
    vals, errors = {}, {}
    for method in ALL:
        ys, widths, errors[method] = predict(method, subjects, runs, crosscheck=True)
        vals[method] = [
            measured(subjects[method], method, r, y, w)
            for r, y, w in zip(runs, ys, widths, strict=True)
        ]
    groups = summarize([study.index[r.source_sha256] for r in runs], vals, validation=True)
    gates = criteria(groups, passed)
    winner = "limited" if all(gates.values()) else "bam-m3"
    if (passed, files) != eligibility(study, root):
        raise ValueError("Inputs changed during selection")
    report = dict(
        plan_sha256=PLAN_SHA,
        files=files,
        validation=inventory(runs),
        validation_ids=[r.source_sha256 for r in runs],
        groups=groups,
        tolerances_rad=1e-9,
        discrepancies_rad=errors,
        qualification=gates,
        validation_choice=winner,
    )
    check_choice(report, passed)
    save(root / DECISION, report)
    print(gates, winner, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    select(Study(args.archive), args.destination)
