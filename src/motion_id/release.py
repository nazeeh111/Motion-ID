"""Supported MD-300 deployment choices, distinct from the frozen profile experiment."""

from importlib.resources import as_file, files

from .fit import fit as identify
from .model import Model
from .public import example as profile_example

RETAINED = {"side": "matched", "knee": "matched", "hip": "profiled"}


def model(axis="side", *, profiled=False):
    """Load a fitted plant without opening an example recording."""
    if axis not in RETAINED:
        raise ValueError("Choose side, knee or hip")
    method = "profiled" if profiled else RETAINED[axis]
    name = axis if method == "profiled" else axis + "-m3"
    with as_file(files("motion_id").joinpath("assets", name + ".json")) as path:
        m = Model.load(path)
    if m.output != axis or m.provenance["chosen_method"] != method:
        raise ValueError("Invalid release model")
    return m


def example(axis="side", *, profiled=False):
    """Return the retained plant and a full held-out high-inertia frequency sweep."""
    candidate, recording = profile_example(axis)
    m = candidate if profiled else model(axis)
    used = set(m.provenance["raw_members"]) | set(m.provenance["validation_source_ids"])
    if recording.source_sha256 in used:
        raise ValueError("Example overlaps development")
    return m, recording


def fit(records, *, calibration=(), variant="recommended", budget=1024, seed=42, fast=False):
    """Use M3 on side and knee. Use the automatic excitation rule on hip."""
    records = tuple(records)
    if variant == "recommended":
        variant = "auto" if records and records[0].rig.output == "hip" else "bam-m3"
    return identify(
        records, calibration=calibration, variant=variant, budget=budget, seed=seed, fast=fast
    )


def score(recording, prediction, uncertainty=None):
    """Report the same interval score for fixed and adaptive half-widths."""
    import numpy as np

    from .intervals import radii
    from .model import score as point_score

    stats = point_score(recording, prediction, uncertainty)
    if uncertainty is not None:
        w = radii(uncertainty, recording, prediction)[1:]
        e = abs(np.asarray(prediction)[1:] - recording.position[1:])
        stats.update(
            missed_ticks=int((e > w).sum()),
            interval_score_rad=float(np.mean(2 * w + 20 * np.maximum(0, e - w))),
        )
    return stats
