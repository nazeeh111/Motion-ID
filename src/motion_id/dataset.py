"""Public, digest-pinned benchmark. No optional account or tracking service."""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .records import ARCHIVE_SHA, ARCHIVE_URL, Recording, digest, encode, import_md300


def fetch(path):
    """Download only on request. Reject different bytes even for cached files."""
    path = Path(path)
    if path.exists():
        if digest(path.read_bytes()) != ARCHIVE_SHA:
            raise ValueError("Existing archive has the wrong SHA-256")
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    # Verify the entire stream before publishing a new file. Use an anonymous
    # temporary file, so cleanup never requires removing a destination directory.
    with tempfile.TemporaryFile() as tmp:
        h = hashlib.sha256()
        with urllib.request.urlopen(ARCHIVE_URL, timeout=120) as src:
            while chunk := src.read(2**20):
                h.update(chunk)
                tmp.write(chunk)
        if h.hexdigest() != ARCHIVE_SHA:
            raise ValueError("Download failed integrity check")
        tmp.seek(0)
        with path.open("xb") as out:
            shutil.copyfileobj(tmp, out, length=2**20)
    return path


def role(record, rank):
    """Applies only to the pinned archive. Repeats stay together."""
    if record.family in ("gait_hip", "sin_time_square"):
        return record.family
    if record.rig.kp == 120:
        return "gain120"
    f = ("lift_and_drop", "sin_sin", "up_and_down").index(record.family)
    k = (40, 80, 160).index(record.rig.kp)
    bucket = (rank + 3 * f + k) % 8
    return "validation" if bucket == 0 else "calibration" if bucket < 3 else "fit"


def prepare(archive, out):
    """Materialize all raw hip logs on the common causal command grid."""
    archive, out = Path(archive), Path(out)
    if digest(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("Wrong archive digest")
    out.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(archive) as z:
        logs = {
            name: import_md300(z.read(name))
            for name in sorted(z.namelist())
            if name.startswith("md300_logs/id_2/raw/") and name.endswith(".json")
        }
    if len(logs) != 168 or len({v.source_sha256 for v in logs.values()}) != 168:
        raise ValueError("Missing or duplicate hip recording")

    def key(r):
        return r.module, r.rig.arm_length, r.rig.payload_mass

    keys = sorted(set(map(key, logs.values())))
    if len(keys) != 8:
        raise ValueError("Unexpected module and load configuration")
    manifest = []
    outputs = {}
    for name, r in logs.items():
        rank = keys.index(key(r))
        split = role(r, rank)
        prefix = out / split
        prefix.mkdir(exist_ok=True)
        encoded = encode(r.payload())
        path = prefix / Path(name).name
        if path.exists() and path.read_bytes() != encoded:
            raise ValueError(f"Different data already at {path}")
        outputs[path] = encoded
        manifest.append(
            dict(
                member=name,
                raw=r.source_sha256,
                grid=digest(encoded),
                role=split,
                family=r.family,
                rig=rank,
                kp=r.rig.kp,
                n=len(r),
            )
        )
    index = out / "manifest.json"
    index_bytes = (json.dumps(manifest, indent=2) + "\n").encode()
    if index.exists() and index.read_bytes() != index_bytes:
        raise ValueError("Different data manifest already present")
    outputs[index] = index_bytes
    for target, content in outputs.items():
        if not target.exists():
            with target.open("xb") as f:
                f.write(content)
    return manifest


def load_split(directory, role):
    """Verify the stored record digests. Never glob arbitrary adjacent JSON."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    result = []
    for row in manifest:
        if row["role"] != role:
            continue
        path = directory / role / Path(row["member"]).name
        if digest(path.read_bytes()) != row["grid"]:
            raise ValueError(f"Grid recording changed at {path}")
        result.append(Recording.load(path))
    if not result:
        raise ValueError(f"Empty split {role}")
    return result
