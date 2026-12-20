"""Use the packaged ST3025 calibration, or rebuild it from its raw members."""

import zipfile
from dataclasses import replace
from pathlib import Path

from ..records import digest
from .fit import fit, provenance
from .plant import Model
from .records import SHA, URL, Recording, import_raw

ASSETS = Path(__file__).with_name("assets")


def release_model():
    """Load the retained plant without accessing its test example."""
    return Model.load(ASSETS / "model.json")


def example():
    """A complete gain-8 sweep at the sixth of seven ordered inertias."""
    model = release_model()
    r = Recording.load(ASSETS / "sweep.json")
    if (
        r.source_sha256 in model.provenance["raw_members"]
        or r.family != "sin_time_square"
        or r.rig.kp != 8
    ):
        raise ValueError("Inconsistent test example")
    return model, r


def refit(model, archive, *, fast=False):
    """Rebuild from the exact fit and interval inputs without loading the demo."""
    info = model.provenance
    if (
        info.get("archive_sha256") != SHA
        or info.get("source_release") != URL
        or digest(Path(archive).read_bytes()) != SHA
    ):
        raise ValueError("Expected the original public ST3025 archive and calibration")
    keys = [x["source_sha256"] for key in ("fit", "calibration") for x in info[key]]
    if len(keys) != len(set(keys)) or set(info["raw_members"]) != set(keys):
        raise ValueError("Different, missing or overlapping runs")
    groups = {}
    with zipfile.ZipFile(archive) as z:
        for role in ("fit", "calibration"):
            groups[role] = [
                import_raw(z.read(info["raw_members"][x["source_sha256"]])) for x in info[role]
            ]
            if provenance(groups[role]) != info[role]:
                raise ValueError("Changed acquisition or sampling")
    rebuilt = fit(
        groups["fit"],
        calibration=groups["calibration"],
        seed=info["seed"],
        budget=info["budget"],
        variant=info["variant"],
        fast=fast,
    )
    extra = {
        k: info[k] for k in ("plan_sha256", "source_release", "archive_sha256", "raw_members")
    }
    return replace(rebuilt, provenance={**rebuilt.provenance, **extra})
