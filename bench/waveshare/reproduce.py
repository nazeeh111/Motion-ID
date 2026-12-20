"""Repeat ST3025 validation, complete test scoring, interventions and backend checks."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from motion_id.st3025 import fetch

from ..upgrade.examples import write
from ..upgrade.reference import THREADS
from ..upgrade.study import read
from ..upgrade.verify import close
from .acquisitions import Acquisitions
from .check_validation import CHECK, reconstruct
from .freeze import verify_seal
from .pairs import paired
from .plan import PLAN, build
from .study import ROOT
from .verify import REPORT, verify


def reproduce(destination, archive=None, *, traces=False):
    destination = destination.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Please supply a new or empty directory")
    os.environ.update(dict.fromkeys(THREADS, "1"))
    raw = fetch(archive.resolve() if archive else destination / "waveshare_st3025_raw.zip")
    manifest = verify_seal(ROOT)
    for k in manifest["evidence"]:
        write(destination / k, (ROOT / k).read_bytes())
    if verify_seal(destination) != manifest or build(raw) != read(PLAN):
        raise ValueError("Different model, waveform assignment or evidence")
    checked = reconstruct(Acquisitions(raw), destination)
    close(checked, read(ROOT / CHECK), "Development panel", atol=1e-9)
    for job in ("audit", "evaluate", "parity", "package"):
        print("ST3025", job, flush=True)
        command = [
            sys.executable,
            "-B",
            "-m",
            "bench.waveshare.acquisitions",
            str(raw),
            str(destination),
            job,
        ]
        if job == "evaluate" and traces:
            command.append("--traces")
        subprocess.run(command, cwd=ROOT, check=True)
    write(destination / REPORT / "paired-runs.csv", paired(destination))
    groups = verify(destination, check_traces=traces)
    close(groups, read(ROOT / REPORT / "summary.json")["groups"], "Published groups", atol=1e-7)
    close(
        read(destination / REPORT / "acquisitions.json"),
        read(ROOT / REPORT / "acquisitions.json"),
    )
    print("Reproduced all ST3025 comparisons in", destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--archive", type=Path, help="Existing verified source ZIP or download destination"
    )
    p.add_argument("--traces", action="store_true")
    a = p.parse_args()
    reproduce(a.destination, a.archive, traces=a.traces)
