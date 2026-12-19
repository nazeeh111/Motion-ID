"""Run in a fresh destination to avoid overwriting any shipped evidence."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from motion_id.dataset import fetch, prepare

from .common import THREAD_KEYS

ROOT = Path(__file__).resolve().parents[1]


def reproduce(out, archive=None, score_only=False):
    env = os.environ.copy()
    env.update(dict.fromkeys(THREAD_KEYS, "1"))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory, found files in {out}")
    out.mkdir(parents=True, exist_ok=True)

    def run(module, *args):
        command = [sys.executable, "-m", f"bench.{module}", *map(str, args)]
        print("Running", module, *args, flush=True)
        subprocess.run(command, cwd=out, env=env, check=True)

    archive = archive.resolve() if archive else fetch(out / "md300_logs.zip")
    prepare(archive, out / "data")
    run("audit", archive)
    if score_only:
        (out / "models").mkdir()
        for name in ("sysid", "bam-m3", "learned", "motion"):
            shutil.copyfile(ROOT / f"models/{name}.json", out / f"models/{name}.json")
            shutil.copyfile(ROOT / f"results/fit-{name}.json", out / f"results/fit-{name}.json")
    else:
        for name in ("sysid", "bam-m3", "motion", "learned"):
            run("train", name)
    run("evaluate", "select")
    run("evaluate", "test")
    run("parity")
    run("check_results")
    if not score_only:
        run("sensitivity", archive)
        for method in (
            "bam-m3",
            "bam-fused",
            "bam-upstream",
            "motion-fused",
            "motion",
            "nominal",
            "sysid",
            "learned",
        ):
            run("policy", method)
        run("paired")
    print("Completed", out / "results/summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path, help="A local copy of md300_logs.zip")
    p.add_argument(
        "--score-only", action="store_true", help="Verify and replay the supplied fits"
    )
    opts = p.parse_args()
    reproduce(opts.output, opts.archive, opts.score_only)
