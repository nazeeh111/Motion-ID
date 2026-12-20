"""Bind the ST3025 experiment to previously committed source and measured costs."""

import argparse
import json
from pathlib import Path

from motion_id.records import digest

from ..upgrade.examples import write
from ..upgrade.freeze import BAM_COMMIT, git_check, loaded
from ..upgrade.freeze import sources as base_sources
from ..upgrade.study import read, save
from .check_validation import CHECK
from .select import DECISION
from .study import ROOT

SEAL = Path(__file__).with_name("frozen.json")
EXPERIMENT = (
    "__init__ plan study calibrate timing controls comparison reference select check_validation freeze evaluate parity"
).split()
PACKAGE = "__init__ records fit plant batch native public".split()


def sources():
    return sorted(
        base_sources()
        + ["src/motion_id/st3025/plant.c", "bench/waveshare/plan.json"]
        + [f"src/motion_id/st3025/{k}.py" for k in PACKAGE]
        + [f"bench/waveshare/{k}.py" for k in EXPERIMENT]
    )


def upstream():
    import bam

    root = Path(bam.__file__).resolve().parent
    names = (
        "__init__.py",
        "actuator.py",
        "actuators.py",
        "parameter.py",
        "testbench.py",
        "model.py",
        "simulate.py",
        "waveshare/__init__.py",
        "waveshare/actuator.py",
    )
    return {k: digest((root / k).read_bytes()) for k in names}


def inventory(root):
    evidence = read(root / DECISION)["files"]
    if any(
        not k.startswith(("results/st3025/", "models/st3025/"))
        or ".." in Path(k).parts
        or not k.endswith(".json")
        for k in evidence
    ):
        raise ValueError("Invalid decision path")
    values = {k: digest((root / k).read_bytes()) for k in evidence}
    if values != evidence:
        raise ValueError("Different calibration or timing artifact")
    values[DECISION] = digest((root / DECISION).read_bytes())
    report = read(root / CHECK)
    decision = read(root / DECISION)
    if (
        report["decision_sha256"] != values[DECISION]
        or report["qualification"] != decision["qualification"]
        or report["validation_choice"] != decision["validation_choice"]
    ):
        raise ValueError("Decision disagrees with the reconstruction")
    values[CHECK] = digest((root / CHECK).read_bytes())
    return dict(
        code={k: digest(loaded(k).read_bytes()) for k in sources()},
        evidence=values,
        upstream_commit=BAM_COMMIT,
        upstream=upstream(),
    )


def seal(revision):
    body = {"revision": revision, **inventory(ROOT)}
    git_check(revision, body)
    save(SEAL, body)
    pin = (
        '"""Published ST3025 pre-test revision and manifest digest."""\n\n'
        f'REVISION = "{revision}"\n'
        f'SHA256 = "{digest(SEAL.read_bytes())}"\n'
    )
    write(SEAL.with_name("pin.py"), pin.encode())


def verified_manifest(root):
    from .pin import REVISION, SHA256

    raw = SEAL.read_bytes()
    if digest(raw) != SHA256:
        raise ValueError("Unrecognized ST3025 manifest")
    manifest = json.loads(raw)
    if (
        manifest["revision"] != REVISION
        or digest((root / DECISION).read_bytes()) != manifest["evidence"][DECISION]
    ):
        raise ValueError("ST3025 decision changed")
    return manifest


def verify_seal(root):
    manifest = verified_manifest(root)
    if manifest != {"revision": manifest["revision"], **inventory(root)}:
        raise ValueError("Different ST3025 executable or evidence")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.seal:
        seal(a.seal)
    m = verify_seal(ROOT)
    if a.git:
        git_check(m["revision"], m)
    print("Verified ST3025 pre-test revision", m["revision"])
