"""Supply both active and passive ST3025 panels to the offline trace explorer."""

import csv

import numpy as np

from motion_id.st3025 import Model

from ..upgrade.study import read
from ..upgrade.trace import FAMILIES, compact, summary
from .plan import PLAN, TEST
from .verify import REPORT, verify

LABELS = {
    "bam-m3": "BAM M3 · refit",
    "weighted-m3": "BAM M3 · weighted loss",
    "limited": "Torque limit · adaptive interval",
    "nominal": "Nominal MuJoCo",
    "sysid": "MuJoCo SysID",
    "learned": "History MLP",
}


def series(root):
    verify(root)
    retained = read(root / REPORT / "summary.json")["retained"]
    model = Model.load(root / f"models/st3025/{retained}.json")
    meta = {x["source"]: x for x in read(PLAN)}
    rigs = {
        meta[x["source_sha256"]]["rank"]: x["rig"]
        for role in ("fit", "calibration")
        for x in model.provenance[role]
    }
    with (root / REPORT / "trajectories.csv").open(newline="") as f:
        table = {(r["source"], r["method"]): r for r in csv.DictReader(f)}
    out = []
    for key, row in meta.items():
        if row["role"] not in TEST:
            continue
        rig = rigs[row["rank"]]
        with np.load(root / "local/st3025-traces" / (key + ".npz"), allow_pickle=False) as z:
            q = z["measured"]
            fits = {}
            for name in LABELS:
                y, w = z[name], z[name + "_radius"]
                item = summary(y, q, w)
                for k, value in item.items():
                    np.testing.assert_allclose(
                        value, float(table[key, name][k]), atol=1e-12, rtol=0
                    )
                fits[name] = dict(
                    y=compact(y),
                    band=float(w[0]) if np.ptp(w) == 0 else compact(w),
                    stats={k: float(v) for k, v in item.items()},
                )
            out.append(
                dict(
                    axis="st3025",
                    role=row["role"],
                    rank=row["rank"],
                    cell=row["rank"],
                    source=key,
                    member=row["member"],
                    kp=row["kp"],
                    volts=row["voltage_v"],
                    family="Passive · drive off"
                    if row["role"] == "passive"
                    else FAMILIES[row["family"]],
                    grams=round(rig["payload_mass"] * 1000, 2),
                    mm=round(rig["arm_length"] * 1000, 3),
                    method=retained,
                    q=compact(q),
                    u=compact(z["goal"]),
                    on=z["enabled"].astype(int).tolist(),
                    fits=fits,
                )
            )
    if len(out) != 84:
        raise ValueError("Incomplete ST3025 panel")
    return out
