"""Offline examples and repeatable calibration from digest-pinned data."""

import zipfile
from dataclasses import replace
from importlib.resources import as_file, files
from pathlib import Path

from .fit import fit, provenance
from .model import Model
from .records import ARCHIVE_SHA, ARCHIVE_URL, OUTPUTS, Recording, digest, import_md300


def example(axis="side"):
    """Return a calibrated servo and a whole sweep excluded from calibration."""
    if axis not in OUTPUTS:
        raise ValueError("Choose side, hip or knee")
    assets = files("motion_id").joinpath("assets")
    with as_file(assets.joinpath(f"{axis}.json")) as model_path:
        model = Model.load(model_path)
    with as_file(assets.joinpath(f"{axis}-sweep.json")) as run_path:
        recording = Recording.load(run_path)
    meta = model.provenance
    development = set(meta["raw_members"]) | set(meta["validation_source_ids"])
    if (
        recording.source_sha256 in development
        or model.output != axis
        or recording.rig.output != axis
        or recording.family != "sin_time_square"
        or recording.rig.kp != 40
    ):
        raise ValueError("Mismatched or reused demonstration data")
    return model, recording


def refit(model, archive, *, fast=False):
    """Refit a public model independently. No weights are copied from the input."""
    archive = Path(archive)
    meta = model.provenance
    if meta.get("archive_sha256") != ARCHIVE_SHA or "raw_members" not in meta:
        raise ValueError("Expected a Motion ID v0.2 release model")
    if digest(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("Unexpected data archive")
    entries = meta["raw_members"]
    ids = [r["source_sha256"] for part in ("fit", "calibration") for r in meta[part]]
    validation = set(meta.get("validation_source_ids", []))
    if (
        not isinstance(entries, dict)
        or len(ids) != len(set(ids))
        or set(ids) != set(entries)
        or set(ids) & validation
    ):
        raise ValueError("Inconsistent calibration membership")
    runs = {}
    with zipfile.ZipFile(archive) as z:
        for key in ids:
            raw = z.read(entries[key])
            if digest(raw) != key:
                raise ValueError("Wrong raw source")
            r = import_md300(raw)
            model.check_rig(r.rig)
            runs[key] = r
    parts = {}
    for part in ("fit", "calibration"):
        records = [runs[r["source_sha256"]] for r in meta[part]]
        if provenance(records) != meta[part]:
            raise ValueError(f"Different {part} signals")
        parts[part] = records
    if meta["budget"] != 1024 or meta["seed"] != 42:
        raise ValueError("Unsupported release budget or seed")
    rebuilt = fit(
        parts["fit"],
        calibration=parts["calibration"],
        fast=fast,
        variant=meta["variant"],
        seed=meta["seed"],
        budget=meta["budget"],
    )
    return replace(
        rebuilt,
        provenance={
            **rebuilt.provenance,
            "archive_sha256": ARCHIVE_SHA,
            "source_release": ARCHIVE_URL,
            "raw_members": entries.copy(),
        },
    )
