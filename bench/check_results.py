"""Check report integrity independently from the training and scoring scripts."""

import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from motion_id import Model
from motion_id.records import digest

from .common import MODELS, RESULTS, TEST, check_fit, load, read

MATCHED = ("bam-m3", "motion", "nominal", "sysid", "learned")
EXTERNAL = ("published-m3", "published-m6")


def check():
    manifest = read(Path(__file__).with_name("split.json"))
    roles = {r["raw"]: r["role"] for r in manifest}
    assert len(roles) == len(manifest) == 168
    assert Counter(roles.values()) == dict(
        fit=48, validation=9, calibration=19, gain120=28, gait_hip=32, sin_time_square=32
    )
    index = {r["raw"]: r for r in manifest}
    tests = {r for r in roles if roles[r] in TEST}
    train = load("fit")
    selection = read(RESULTS / "selection.json")
    summary = read(RESULTS / "summary.json")
    bands = read(RESULTS / "uncertainty.json")
    for name in set(MATCHED) - {"nominal"}:
        assert selection["inputs"][name] == check_fit(name, train)
    assert (
        summary["selected"]
        == selection["selected"]
        == min(MATCHED, key=lambda n: selection["scores"][n]["mae_rad"])
    )
    model = Model.load(MODELS / "md300-hip.json")
    assert model.params == Model.load(MODELS / (summary["selected"] + ".json")).params
    for label in ("fit", "calibration"):
        assert {row["source_sha256"] for row in model.provenance[label]} == {
            k for k, v in roles.items() if v == label
        }
    assert model.uncertainty == bands[summary["selected"]]
    with (RESULTS / "trajectories.csv").open() as f:
        items = list(csv.DictReader(f))
    seen = Counter((r["method"], r["source"]) for r in items)
    assert seen == Counter((m, t) for m in MATCHED + EXTERNAL for t in tests)
    buckets = defaultdict(list)
    for r in items:
        m, s = r["method"], r["source"]
        assert int(r["n"]) == index[s]["n"] - 1
        assert (
            0 <= float(r["coverage"]) <= 1
            and float(r["width_rad"]) == 2 * bands[m]["radius_rad"]
        )
        assert float(r["abs_drift_rad"]) == abs(float(r["drift_rad"]))
        for group in ["all", roles[s]] + (["unseen-families"] if roles[s] != "gain120" else []):
            buckets[group, m].append(r)
    for (group, method), rows in buckets.items():
        saved = summary["groups"][group]
        assert saved["runs"] == len(rows)
        for key, value in saved["stats"][method].items():
            if key == "median_mae_rad":
                expected = statistics.median(float(r["mae_rad"]) for r in rows)
            elif key == "worst_mae_rad":
                expected = max(float(r["mae_rad"]) for r in rows)
            else:
                expected = statistics.mean(float(r[key]) for r in rows)
            assert np.isclose(value, expected, atol=1e-13, rtol=1e-13), (group, method, key)
    parity = read(RESULTS / "parity.json")
    assert parity["post_initial_ticks"] == sum(index[t]["n"] - 1 for t in tests)
    assert parity["model_sha256"] == digest((MODELS / "md300-hip.json").read_bytes())
    print(
        "Verified 168 sources, four fitted candidates, selection, calibrated model and 644 held-out results."
    )


if __name__ == "__main__":
    check()
