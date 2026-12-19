"""Repeat the entire calibration and policy-timing comparison on this machine.

Use an empty output directory and an independent v0.1.0 environment.
The new measurements and decision stay separate from the published test.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from motion_id.dataset import fetch

from .controls import EXTRAS, TRAINED
from .design import AXES, design
from .reference import THREADS
from .select import SELECTION
from .study import ROOT, Study, read
from .train import METHODS


def run(destination, source, old_python, old_checkout):
    out = destination.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty directory")
    env = {**os.environ, **dict.fromkeys(THREADS, "1")}
    archive = fetch(source.resolve() if source else out / "md300_logs.zip")
    if design(archive) != Study(archive).rows:
        raise ValueError("Unexpected split")

    def invoke(job, *args):
        print(job, *args, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-m", "bench.upgrade." + job, archive, out, *args],
            check=True,
            cwd=ROOT,
            env=env,
        )

    # Keep the original environment's executable path even when it is a symlink.
    for axis in AXES:
        for method in METHODS:
            invoke("train", axis, method)
            if method != "profiled":
                split = "role" if method == "matched" else "legacy"
                subprocess.run(
                    [
                        old_python.absolute(),
                        "-I",
                        "-B",
                        ROOT / "bench/upgrade/reference.py",
                        archive,
                        axis,
                        split,
                        out / f"results/v02/wheel-{axis}-{method}.json",
                    ],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )
        for method in TRAINED:
            invoke("controls", axis, method)
        for method in EXTRAS:
            invoke("extra_bands", axis, method)
        invoke("performance", old_checkout.resolve(), axis)
        for arm in ("v01", "profiled"):
            invoke("performance", old_checkout.resolve(), axis, "--isolated", arm)
    invoke("select")
    for root in (ROOT, out):
        print(
            root,
            {
                axis: item["selected"]
                for axis, item in read(root / SELECTION)["outputs"].items()
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--v01-python", type=Path, required=True)
    p.add_argument("--v01-checkout", type=Path, required=True)
    a = p.parse_args()
    run(a.destination, a.archive, a.v01_python, a.v01_checkout)
