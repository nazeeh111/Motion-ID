"""Bundle public per-tick traces into a standalone, offline comparison figure."""

import argparse
import json
from pathlib import Path

from motion_id import DT, Recording, score

from .common import RESULTS, read
from .evaluate import FAIR, predict


def write_figure(destination):
    selected = read(RESULTS / "selection.json")["selected"]
    recs = [
        Recording.load(Path("examples/hip") / f"{name}.json")
        for name in ("drop", "chirp", "gait")
    ]
    labels = ["Lift and release", "Frequency sweep", "Walking gait"]
    methods = {
        "bam-m3": "BAM M3 refit",
        "nominal": "Nominal MuJoCo",
        "motion": "Extended model",
        "learned": "History MLP",
        "sysid": "MuJoCo SysID",
    }
    series = [
        dict(
            name=label,
            kp=r.rig.kp,
            kg=r.rig.payload_mass,
            q=r.position.tolist(),
            u=r.command.tolist(),
            on=r.enabled.astype(int).tolist(),
            fits={},
            source=r.source_sha256,
        )
        for label, r in zip(labels, recs, strict=True)
    ]
    widths = read(RESULTS / "uncertainty.json")
    for name in FAIR:
        for i, y in enumerate(predict(name, recs)):
            metric = score(recs[i], y, widths[name])
            series[i]["fits"][name] = {
                "y": y.tolist(),
                "mae": metric["mae_rad"],
                "coverage": metric["coverage"],
                "limit": widths[name]["radius_rad"],
            }
    payload = dict(dt=DT, selected=selected, series=series, methods=methods)
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("trace.html").read_text()
    destination.write_text(template.replace("/*MOTION_TRACES*/", raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    write_figure(parser.parse_args().out)
