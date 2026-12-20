"""Public ST3025 predictions, evidence and CLI selection must agree."""

import json
from pathlib import Path

import numpy as np
import pytest

from bench.waveshare.pairs import paired
from bench.waveshare.verify import REPORT, verify
from motion_id import st3025 as st
from motion_id.cli import main
from motion_id.st3025.experiment import sweep_candidate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/st3025"


def test_st3025_evidence():
    result = verify()
    assert result["all"]["bam-m3"]["runs"] == 57
    assert result["sweep"]["limited"]["runs"] == 16
    assert paired(ROOT) == (ROOT / REPORT / "paired-runs.csv").read_bytes()
    q = result["all"]
    assert q["limited"]["mae_rad"] > 1.05 * q["bam-m3"]["mae_rad"]
    assert q["limited"]["gap"] < q["bam-m3"]["gap"]


def test_st3025_default_and_challenger(capsys):
    m, r = st.example()
    assert m.params.torque_limit_nm is None
    for plant, flags in ((m, []), (sweep_candidate(), ["--limited"])):
        variant = plant.provenance["variant"]
        assert st.Model.load(ROOT / f"models/st3025/{variant}.json") == plant
        assert r.source_sha256 not in plant.provenance["raw_members"]
        y = st.replay(plant, r)
        main(["st3025", "demo", *flags])
        actual = json.loads(capsys.readouterr().out)
        assert actual["variant"] == variant
        assert actual["outside_fit_envelope"] == ["unseen_gain"]
        assert actual["used_for_fit_or_calibration"] is False
        for key, val in st.score(plant, r, y).items():
            assert actual[key] == pytest.approx(val)


def test_st3025_default_cli_fit(tmp_path):
    # Only a single non-sweep input. The retained M3 rule must be usable.
    out = tmp_path / "calibrated.json"
    main(["st3025", "fit", str(DATA / "fit-2.json"), "--budget", "16", "-o", str(out)])
    plant = st.Model.load(out)
    assert plant.provenance["variant"] == "bam-m3"
    assert plant.band is None
    r = st.Recording.load(DATA / "validation-0.json")
    assert np.isfinite(st.replay(plant, r)).all()


def test_st3025_reject_any_unregistered_repeat():
    from bench.waveshare.acquisitions import audit

    r = st.Recording.load(DATA / "validation-0.json")
    row = {"role": "validation", "source": r.source_sha256}
    with pytest.raises(ValueError, match="Duplicate"):
        audit([row, row], [r, r])
