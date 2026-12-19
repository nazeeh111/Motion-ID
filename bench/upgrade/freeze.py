"""Check the complete pre-test source and decision against its public Git snapshot.

The snapshot covers the main code path, external BAM simulator and parameters,
diagnostics, model files, and all the evidence used to choose them. An ordinary
replay needs the digest in pin.py and the manifest, without a local Git history.
"""

import argparse
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

import motion_id
from motion_id.records import digest

from .design import AXES
from .examples import write
from .study import ROOT, read, save

DECISION = "results/v02/selection.json"
SEAL = Path(__file__).with_name("frozen.json")
BAM_COMMIT = "a3d02daa3d97c0af5736bc9f47b3209537db7141"
BENCH = ("__init__ common policy bam_reference learned mujoco_id parity").split()
STUDY = (
    "__init__ design study select extra_bands controls train reference performance "
    "evaluate parity causality examples evidence metrics freeze audit"
).split()
PACKAGE = ("__init__ batch fit intervals model native records public dataset").split()


def sources():
    return sorted(
        ["bench/upgrade/plan.json", "bench/requirements.txt", "src/motion_id/loss.c"]
        + [f"bench/{stem}.py" for stem in BENCH]
        + [f"bench/upgrade/{stem}.py" for stem in STUDY]
        + [f"src/motion_id/{stem}.py" for stem in PACKAGE]
    )


def artifacts(root):
    decision = read(root / DECISION)
    files = {DECISION}
    for axis in AXES:
        files.update(decision["outputs"][axis]["files"])
        files.add(f"src/motion_id/assets/{axis}.json")
    if any(
        not name.startswith(("results/v02/", "models/v02/", "src/motion_id/assets/"))
        or ".." in Path(name).parts
        or not name.endswith(".json")
        for name in files
    ):
        raise ValueError("Invalid artifact path")
    return sorted(files)


def loaded(name):
    prefix = "src/motion_id/"
    if name.startswith(prefix):
        return Path(motion_id.__file__).resolve().parent / name.removeprefix(prefix)
    return ROOT / name


def upstream():
    import bam

    base = Path(bam.__file__).resolve().parent
    names = [
        "__init__.py",
        "model.py",
        "simulate.py",
        "actuator.py",
        "actuators.py",
        "parameter.py",
        "mangdang/actuator.py",
        "mangdang/pendulum.py",
        "mangdang/__init__.py",
    ] + [
        f"params/mangdang_md300_id_{axis}/{method}.json"
        for axis in (1, 2, 3)
        for method in ("m3", "m6")
    ]
    return {name: digest((base / name).read_bytes()) for name in names}


def snapshot(root):
    return {
        "code": {name: digest(loaded(name).read_bytes()) for name in sources()},
        "evidence": {name: digest((root / name).read_bytes()) for name in artifacts(root)},
        "upstream_bam_commit": BAM_COMMIT,
        "upstream": upstream(),
    }


def git_check(revision, manifest):
    """Read committed bytes directly, independent of the checkout and index."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a full Git commit")
    files = {**manifest["code"], **manifest["evidence"]}
    raw = subprocess.check_output(
        ["git", "archive", "--format=tar", revision, "--", *sorted(files)], cwd=ROOT
    )
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for name, sha in files.items():
            if digest(archive.extractfile(name).read()) != sha:
                raise ValueError(f"Different from Git {revision} at {name}")


def seal(revision):
    manifest = {"revision": revision, **snapshot(ROOT)}
    git_check(revision, manifest)
    save(SEAL, manifest)
    pin = (
        '"""Generated public pre-test pin. See freeze.py and the recorded Git commit."""\n\n'
        f'REVISION = "{revision}"\n'
        f'SHA256 = "{digest(SEAL.read_bytes())}"\n'
    )
    write(SEAL.with_name("pin.py"), pin.encode())
    print(pin)


def check_seal(root):
    from .pin import REVISION, SHA256

    raw = SEAL.read_bytes()
    if digest(raw) != SHA256:
        raise ValueError("Unrecognized pre-test manifest")
    manifest = json.loads(raw)
    evidence = manifest["evidence"]
    if (
        manifest["revision"] != REVISION
        or digest((root / DECISION).read_bytes()) != evidence[DECISION]
    ):
        raise ValueError("Selection changed since the pre-test commit")
    actual = snapshot(root)
    for kind, expected in actual.items():
        if manifest[kind] != expected:
            if isinstance(expected, dict):
                bad = sorted(
                    k
                    for k in set(expected) | set(manifest[kind])
                    if expected.get(k) != manifest[kind].get(k)
                )
                raise ValueError(f"Changed pre-test {kind} files {bad}")
            raise ValueError(f"Changed pre-test {kind}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", help="Create the pin from a committed selection")
    parser.add_argument("--git", action="store_true", help="Verify against local Git history")
    args = parser.parse_args()
    if args.seal:
        seal(args.seal)
    doc = check_seal(ROOT)
    if args.git:
        git_check(doc["revision"], doc)
    print("Verified pre-test revision", doc["revision"])
