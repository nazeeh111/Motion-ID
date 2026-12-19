"""Independent data audit, no assumption that SO-101 and MD-300 share hardware."""

import argparse
from pathlib import Path

import numpy as np
from _duckdb import connect

from motion_id.records import digest

from .common import RESULTS, dump

FILENAME = "so101-sysid-50motion-train-actuator-bandwidth.parquet"
SHA256 = "fd635358a50977901a316b87511b03966166eb35612bacdc0d5e6e60a85b94a6"


def describe(v):
    return dict(
        zip(
            ("min", "median", "p99", "max"),
            np.quantile(v, [0, 0.5, 0.99, 1]).tolist(),
            strict=True,
        )
    )


def audit(path):
    if digest(path.read_bytes()) != SHA256:
        raise ValueError("Unexpected Anchor-Lab sample")
    db = connect(":memory:", config={"threads": "1"})
    db.execute("CREATE TABLE measurement AS SELECT * FROM read_parquet(?)", [str(path)])
    experiments = db.execute("SELECT DISTINCT experiment FROM measurement").fetchall()
    if len(experiments) != 1:
        raise ValueError("Expected one experiment")
    rows, missing = db.execute("""SELECT count(*),count(*) FILTER (
             WHERE field IS NULL OR time_ns IS NULL OR "value" IS NULL OR NOT isfinite("value"))
             FROM measurement""").fetchone()
    if missing:
        raise ValueError("Missing or invalid signals")
    cols = db.execute("""SELECT field,count(*),count(DISTINCT time_ns) FROM measurement
                       GROUP BY 1 ORDER BY 1""").fetchall()
    if any(n != nt for _, n, nt in cols):
        raise ValueError("Duplicate joint signal timestamps")
    joints = sorted({field.split("/")[0] for field, n, nt in cols})

    def pairs(field):
        return db.execute(
            'SELECT time_ns,"value" FROM measurement WHERE field=? ORDER BY time_ns', [field]
        ).fetchall()

    signals = {}
    command_series = []
    ref = None
    for joint in joints:
        t, u = map(np.asarray, zip(*pairs(joint + "/command_q"), strict=True))
        s, q = map(np.asarray, zip(*pairs(joint + "/actual_q"), strict=True))
        if ref is not None and not np.array_equal(t, ref):
            raise ValueError("Command streams have different time bases")
        ref = t
        # Keep epoch nanoseconds as int64 until after subtraction.
        index = np.searchsorted(t, s, side="right") - 1
        valid = index >= 0
        age = (s[valid] - t[index[valid]]) * 1e-6
        nearest_before_first = np.searchsorted(s, t[0], side="right") - 1
        if nearest_before_first < 0:
            raise ValueError("No position measurement before the first goal")
        signals[joint] = dict(
            command_count=len(u),
            reading_count=len(q),
            command_period_ms=describe(np.diff(t) * 1e-6),
            sensor_period_ms=describe(np.diff(s) * 1e-6),
            command_age_ms=describe(age),
            pre_command_readings=int((~valid).sum()),
            command_span_s=float((t[-1] - t[0]) * 1e-9),
            first_goal=float(u[0]),
            last_q_before_first_goal=float(q[nearest_before_first]),
            command_range=[float(u.min()), float(u.max())],
            actual_range=[float(q.min()), float(q.max())],
            tracking_mae_raw_units=float(np.mean(np.abs(q[valid] - u[index[valid]]))),
        )
        command_series.append(u)
    db.close()
    obj = dict(
        file=FILENAME,
        sha256=SHA256,
        experiment=experiments[0][0],
        records=rows,
        fields=len(cols),
        channels=sorted({c.split("/")[1] for c, n, nt in cols}),
        joint_order=joints,
        signals=signals,
        command_correlation=np.corrcoef(command_series).round(8).tolist(),
        interpretation="Native reported units. Tracking error only, no actuator model scored.",
    )
    dump(RESULTS / "anchor.json", obj)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    sample = audit(parser.parse_args().parquet)
    print(sample["records"], sample["signals"]["elbow"])
