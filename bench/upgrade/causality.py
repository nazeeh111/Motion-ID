"""Intervene on labels and future controls after selection, then check every trace."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from motion_id.intervals import radii

from .design import AXES
from .evaluate import review_frozen
from .select import CANDIDATES, predict
from .study import Study, save

START = 620


def hidden(r):
    values = r.position.copy()
    values[1:] = np.where(values[1:] >= 0, -1.0, 1.0)
    if (values[1:] == r.position[1:]).any():
        raise ValueError("Intervention missed a label")
    return replace(r, position=values)


def changed(r):
    if len(r) <= START + 1:
        raise ValueError("Recording too short")
    u, on = r.command.copy(), r.enabled.copy()
    u[START:] = np.where(u[START:] >= 0, -0.6, 0.6)
    on[START:] = True
    return replace(r, command=u, enabled=on)


def run(study, root):
    subjects = review_frozen(study, root)
    data = {}
    for axis in AXES:
        models, decision = subjects[axis]
        runs = study.held_out(axis)
        altered = [hidden(r) for r in runs]
        future = [changed(r) for r in altered]
        tests = {}
        for method in CANDIDATES:
            band = decision["bands"][method]
            a, b, c = [
                predict(root, axis, method, group, models) for group in (runs, altered, future)
            ]
            sums = hashlib.sha256()
            for i, r in enumerate(runs):
                if not np.isfinite(c[i]).all():
                    raise ArithmeticError("Non-finite response")
                np.testing.assert_array_equal(a[i], b[i])
                np.testing.assert_array_equal(b[i][: START + 1], c[i][: START + 1])
                if np.array_equal(b[i][START + 1 :], c[i][START + 1 :]):
                    raise AssertionError("No response to different commands")
                ar, br, cr = [
                    radii(band, d, y)
                    for d, y in ((r, a[i]), (altered[i], b[i]), (future[i], c[i]))
                ]
                np.testing.assert_array_equal(ar, br)
                np.testing.assert_array_equal(br[: START + 1], cr[: START + 1])
                for arr in (b[i], br):
                    sums.update(np.asarray(arr, dtype="<f8").tobytes())
            tests[method] = dict(
                unchanged_after_label_replacement=len(runs),
                unchanged_prefixes=len(runs),
                changed_suffixes=len(runs),
                position_and_radius_sha256=sums.hexdigest(),
            )
            print(axis, method, "checked", len(runs), flush=True)
        data[axis] = dict(
            methods=tests,
            trajectory_count=len(runs),
            labels_replaced_per_method=sum(len(r) - 1 for r in runs),
        )
    save(
        root / "results/v02/causality.json",
        dict(first_altered_command_tick=START, outputs=data),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(Study(args.archive), args.destination)
