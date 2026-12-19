"""Rebuild the small offline example from the pinned full dataset."""

import csv
import json
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

from motion_id.records import ARCHIVE_SHA, digest, import_md300

NAMES = {
    "fit-lift": "2026-10-28_15h40m57",
    "fit-sine": "2026-10-28_15h41m23",
    "fit-reversal": "2026-11-06_16h26m24",
    "calibration": "2026-10-28_15h41m14",
    "validation": "2026-10-28_15h41m58",
    "drop": "2026-10-28_15h42m25",
    "chirp": "2026-10-28_15h41m05",
    "gait": "2026-10-28_15h41m31",
}


def write(archive, out):
    if digest(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("Unexpected source archive")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for label, stem in NAMES.items():
            raw = z.read(f"md300_logs/id_2/raw/{stem}.json")
            r = import_md300(raw)
            if label == "fit-lift":
                with (out / "lift.csv").open("w", newline="") as f:
                    writer = csv.writer(f, lineterminator="\n")
                    writer.writerow(["time_s", "command_rad", "enabled", "position_rad"])
                    for e in json.loads(raw)["entries"]:
                        writer.writerow(
                            [
                                e["timestamp"],
                                e["goal_position"],
                                int(e["torque_enable"]),
                                e["position"],
                            ]
                        )
                (out / "rig.json").write_text(json.dumps(asdict(r.rig), indent=2) + "\n")
            else:
                r.save(out / (label + ".json"))


if __name__ == "__main__":
    write(Path(sys.argv[1]), Path("examples/hip"))
