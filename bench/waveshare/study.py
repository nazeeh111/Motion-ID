"""Checked access to development signals and the independent ST3025 experiment."""

import zipfile
from pathlib import Path

from motion_id.fit import _disjoint
from motion_id.records import digest, encode
from motion_id.st3025 import Model, import_raw
from motion_id.st3025.fit import provenance

from ..upgrade.study import read, threads
from .plan import PLAN, SHA, TEST, check

PLAN_SHA = "85089108ac9d3bb007238476feb0f92d63309cf8c74e24b44e45e1e99ec093fb"
ROOT = Path(__file__).resolve().parents[2]
METHODS = ("bam-m3", "weighted-m3", "limited")
BUDGET = 1024


def inventory(runs):
    return dict(
        runs=len(runs),
        ticks=sum(len(r) - 1 for r in runs),
        signal_sha256=digest(encode(provenance(runs))),
    )


def paths(root, method):
    return root / f"models/st3025/{method}.json", root / f"results/st3025/fit-{method}.json"


class Study:
    def __init__(self, archive):
        self.archive = Path(archive)
        if digest(self.archive.read_bytes()) != SHA or digest(PLAN.read_bytes()) != PLAN_SHA:
            raise ValueError("Changed ST3025 archive or split")
        self.rows = check(read(PLAN))
        self.index = {r["source"]: r for r in self.rows}

    def _read(self, rows):
        runs = []
        with zipfile.ZipFile(self.archive) as z:
            for row in rows:
                r = import_raw(z.read(row["member"]))
                if (
                    r.source_sha256 != row["source"]
                    or r.family != row["family"]
                    or r.rig.kp != row["kp"]
                    or len(r) - 1 != row["ticks"]
                    or r.rig.inertia != row["inertia_kg_m2"]
                    or r.rig.voltage_v != row["voltage_v"]
                ):
                    raise ValueError("Source or rig mismatch")
                runs.append(r)
        _disjoint(runs)
        return runs

    def development(self, role):
        if role not in ("fit", "calibration", "validation"):
            raise ValueError("Development only")
        return self._read([r for r in self.rows if r["role"] == role])

    def testing(self, root):
        from .freeze import verify_seal

        verify_seal(root)
        return self._read([r for r in self.rows if r["role"] in TEST])


def verify(study, root, method):
    path, report = paths(root, method)
    m = Model.load(path)
    info = m.provenance
    r = read(report)
    if (
        method not in METHODS
        or r["method"] != info["variant"]
        or info["variant"] != method
        or r["model_sha256"] != digest(path.read_bytes())
        or r["plan_sha256"] != PLAN_SHA
        or info["plan_sha256"] != PLAN_SHA
        or info["archive_sha256"] != SHA
        or info["seed"] != 42
        or r["threads"] != threads()
        or info["optimizer_passes"] + info["residual_passes"] != BUDGET
        or info["calibration_passes"] != 1
        or r["passes"] != info["budget"]
        or r["passes"] != BUDGET
        or (m.params.torque_limit_nm is not None) != (method == "limited")
        or not m.band
        or m.band.calibration_runs != 13
        or (m.band.method == "conditional") != (method == "limited")
        or not 0 < r["cpu_s"] <= 180
        or not 0 < r["process_peak_rss_mib"] <= 2048
        or not r["wall_s"] > 0
        or not r["compiler_cpu_s"] >= 0
    ):
        raise ValueError("Invalid or over-budget calibration")
    files = {}
    for role in ("fit", "calibration"):
        sig = info[role]
        expected = [row for row in study.rows if row["role"] == role]
        count = sum(x["ticks"] for x in expected)
        if [x["source_sha256"] for x in sig] != [x["source"] for x in expected] or r[
            role
        ] != dict(runs=len(expected), ticks=count, signal_sha256=digest(encode(sig))):
            raise ValueError("Wrong calibration signals")
        files.update({x["source"]: x["member"] for x in expected})
    if info["raw_members"] != files or info["probe_sources"] != [
        x["source"]
        for x in study.rows
        if x["role"] == "fit" and x["family"] == "sin_time_square"
    ]:
        raise ValueError("Wrong fit probes")
    return m, r
