"""Inspect the calibrated sweep challenger separately from the retained M3 plant."""

from .plant import Model
from .public import ASSETS


def sweep_candidate():
    """Load the experimental model that missed the overall MAE requirement."""
    return Model.load(ASSETS / "limited.json")
