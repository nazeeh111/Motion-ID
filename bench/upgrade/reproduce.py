"""Score the frozen models from raw recordings in a separate directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from motion_id.dataset import fetch

from . import controls
from .design import AXES, design
from .examples import write
from .freeze import check_seal
from .reference import THREADS
from .select import SELECTION, choose, evaluate_validation, locked
from .study import ROOT, Study, read
from .verify import close, verify


def validate(study, root):
    """Repeat validation and the independent constant interval calculation."""
    from motion_id.fit import interval

    check_seal(root)
    for axis in AXES:
        models, decision = locked(study, root, axis, full_signals=True)
        val = study.development(axis, "validation")
        cal = study.development(axis, "calibration")
        scores, bands = evaluate_validation(root, axis, models, cal, val)
        for method in controls.EXTRAS:
            fitted = controls.predict(root, axis, method, cal)
            band = interval([(y - r.position)[1:] for y, r in zip(fitted, cal, strict=True)])
            close(band, bands[method], method, atol=1e-7)
        close(scores, decision["scores"], axis, atol=1e-7)
        close(bands, decision["bands"], axis, atol=1e-7)
        choice, allowed = choose(scores, decision["within_runtime"])
        if choice != decision["selected"] or allowed != decision["qualified"]:
            raise ValueError("Different validation result")


def run(destination, archive, *, full=False, traces=False, validation=False):
    destination = destination.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Please specify a new or empty destination")
    os.environ.update(dict.fromkeys(THREADS, "1"))
    manifest = check_seal(ROOT)
    source = archive.resolve() if archive else destination / "md300_logs.zip"
    raw = fetch(source)
    s = Study(raw)
    if design(raw) != s.rows:
        raise ValueError("Different acquisition plan")
    for name in manifest["evidence"]:
        write(destination / name, (ROOT / name).read_bytes())
    check_seal(destination)
    if validation:
        validate(s, destination)
    jobs = ["evaluate"]
    if full:
        jobs.extend(["parity", "causality", "audit"])
    for job in jobs:
        cmd = [sys.executable, "-B", "-m", "bench.upgrade." + job, str(raw), str(destination)]
        if traces and job == "evaluate":
            cmd.append("--traces")
        print("Running", job, flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    groups = verify(destination, full=full)
    release = read(ROOT / "results/v02/summary.json")["groups"]
    close(groups, release, "published aggregate", atol=1e-7)
    if read(destination / SELECTION) != read(ROOT / SELECTION):
        raise ValueError("Different decision")
    print("Reproduced all aggregate comparisons in", destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--archive", type=Path, help="Existing verified ZIP, otherwise downloaded")
    p.add_argument("--traces", action="store_true", help="Also store numerical replay traces")
    p.add_argument("--full", action="store_true", help="Repeat parity, interventions and audit")
    p.add_argument("--validation", action="store_true", help="Rescore validation before test")
    a = p.parse_args()
    run(a.destination, a.archive, traces=a.traces, validation=a.validation, full=a.full)
