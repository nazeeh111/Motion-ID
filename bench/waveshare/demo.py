"""Native replay on the declared ST3025 gain-8 sweep plus all paired results."""

import argparse
import csv
from pathlib import Path

import numpy as np

from motion_id import DT
from motion_id.records import digest
from motion_id.st3025 import Model, Recording, replay

from ..demo import ACCENT, GRID, TEXT, WHITE
from ..upgrade.demo import BLUE, LINE, MINT, Scene, header, sheet, smaller, video
from ..upgrade.study import read, save
from ..upgrade.trace import summary
from .verify import REPORT


def draw(root):
    s = read(root / REPORT / "summary.json")
    groups = s["groups"]
    with (root / REPORT / "trajectories.csv").open(newline="") as f:
        pairs = {}
        for row in csv.DictReader(f):
            if row["role"] == "sweep":
                cell = (int(row["rank"]), int(row["kp"]))
                pairs.setdefault(cell, {})[row["method"]] = float(row["abs_drift_rad"]) * 1000
    if len(pairs) != 16 or s["retained"] != "bam-m3":
        raise ValueError("Expected all ST3025 sweep pairs and retained M3")
    wins = sum(row["limited"] < row["bam-m3"] for row in pairs.values())
    a = sheet()
    header(a, "ST3025    /    16 sweeps    /    57 primary tests")
    a.text(52, 149, f"Limited fit won {wins} of 16 sweeps", 30, WHITE, "bold")
    a.text(52, 192, "Absolute endpoint error in mrad, by load and gain", 18, TEXT)
    a.line([(723, 130), (723, 711)], GRID)
    a.text(52, 237, "Load", 15, TEXT)
    a.text(123, 237, "Kp", 15, TEXT)
    maxval = max(max(r["limited"], r["bam-m3"]) for r in pairs.values())
    step = int(np.ceil(maxval / 400)) * 100

    def scale(x):
        return 199 + 460 * x / (step * 4)

    for k in range(5):
        x = scale(k * step)
        a.text(x, 237, str(step * k), 15, TEXT, anchor="mm")
        a.line([(x, 254), (x, 672)], GRID)
    for i, ((rank, kp), row) in enumerate(sorted(pairs.items())):
        y = 267 + 26 * i
        a.text(74, y, str(rank), 16, TEXT, anchor="mm")
        a.text(130, y, str(kp), 16, TEXT, anchor="mm")
        x = scale(row["bam-m3"])
        z = scale(row["limited"])
        a.line([(x, y), (z, y)], "#748780", 2)
        a.circle(x, y, 5.5, BLUE)
        a.circle(z, y, 4.5, ACCENT)
    for x, label, color in ((205, "M3 · shipped", BLUE), (421, "Torque limit", ACCENT)):
        a.circle(x, 699, 5.5, color)
        a.text(x + 16, 699, label, 17, color)
    a.text(767, 149, "Why M3 remains the default", 30, WHITE, "bold")
    a.text(767, 192, "The all-run error increase exceeded the 5% limit.", 18, TEXT)
    for x, label, color in (
        (767, "Mean per run", TEXT),
        (1210, "M3", BLUE),
        (1370, "Limited", ACCENT),
    ):
        a.text(x, 247, label, 18, color, "bold", anchor="lm" if x == 767 else "rm")
    for i, (title, k, f) in enumerate(
        (
            ("Sweep endpoint", "sweep", "abs_drift_rad"),
            ("Sweep final second", "sweep", "final_second_mae_rad"),
            ("Sweep coverage", "sweep", "coverage"),
            ("All-run coverage", "all", "coverage"),
            ("All-run interval score", "all", "interval_score_rad"),
            ("All-run MAE", "all", "mae_rad"),
            ("Unseen family MAE", "family", "mae_rad"),
        )
    ):
        y = 303 + i * 58
        a.line([(767, y - 29), (1384, y - 29)], LINE)
        a.text(767, y, title, 20, WHITE if i == 5 else TEXT, "bold" if i == 5 else "normal")
        for x, key, c in ((1210, "bam-m3", BLUE), (1370, "limited", ACCENT)):
            v = groups[k][key][f]
            label = f"{100 * v:.2f}%" if f == "coverage" else f"{v * 1000:.2f}"
            a.text(x, y, label, 21, c, "bold", anchor="rm")
    a.line([(52, 731), (1388, 731)], LINE)
    a.text(
        52,
        766,
        "All errors in mrad. Coverage target 90%. Both fits use the same data and 1,024 passes. Passive diagnostics are excluded.",
        18,
        MINT,
    )
    return smaller(a.im)


def capture(root, dest, ffmpeg=None):
    dest.mkdir(parents=True, exist_ok=True)
    directory = root / "src/motion_id/st3025/assets"
    r = Recording.load(directory / "sweep.json")
    if r.rig.kp != 8 or r.family != "sin_time_square" or not r.enabled.all():
        raise ValueError("Unexpected demo")
    models = {k: Model.load(root / f"models/st3025/{k}.json") for k in ("bam-m3", "limited")}
    values = {}
    report = {}
    with np.load(
        root / "local/st3025-traces" / (r.source_sha256 + ".npz"), allow_pickle=False
    ) as z:
        for k, q in (("measured", r.position), ("goal", r.command), ("enabled", r.enabled)):
            np.testing.assert_array_equal(q, z[k])
        for k, m in models.items():
            y = replay(m, r, "mujoco")
            w = m.radii(r, y)
            np.testing.assert_allclose(y, z[k], atol=1e-9, rtol=0)
            np.testing.assert_allclose(w, z[k + "_radius"], atol=1e-9, rtol=0)
            report[k] = dict(
                model_sha256=digest((root / f"models/st3025/{k}.json").read_bytes()),
                max_angle_difference_rad=float(max(abs(y - z[k]))),
                max_radius_difference_rad=float(max(abs(w - z[k + "_radius"]))),
                scores=summary(y, r.position, w),
            )
            values[k] = y, w
    y, w = values["limited"]
    b, bw = values["bam-m3"]
    path = dest / "st3025-sweep.csv"
    with path.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "time_s",
                "command_rad",
                "enabled",
                "measured_rad",
                "bam_m3_rad",
                "bam_m3_radius_rad",
                "limited_rad",
                "limited_radius_rad",
            )
        )
        writer.writerows(
            zip(
                np.arange(len(r)) * DT,
                r.command,
                r.enabled.astype(int),
                r.position,
                b,
                bw,
                y,
                w,
                strict=True,
            )
        )
    scene = Scene(r, y, w, b)
    scene.frame(round(0.92 * scene.last)).save(dest / "st3025-sweep.png")
    end = draw(root)
    end.save(dest / "st3025-results.png")
    result = dict(
        backend="mujoco",
        dt_s=DT,
        source_sha256=r.source_sha256,
        models=report,
        recording_sha256=digest((directory / "sweep.json").read_bytes()),
        steps=scene.last,
        trace_sha256=digest(path.read_bytes()),
    )
    if ffmpeg:
        result["movie"] = video(dest, [scene], end, ffmpeg, "st3025-v0.2.0.mp4")
    save(dest / "st3025-capture.json", result)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ffmpeg")
    a = p.parse_args()
    capture(a.root, a.out, a.ffmpeg)
