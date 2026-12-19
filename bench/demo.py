"""Record an actual native replay as a pendulum diagram and synchronized traces."""

import argparse
import csv
import json
import math
import shlex
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from motion_id import DT, Model, Recording
from motion_id.records import digest

W, H, FPS = 1280, 720, 24
D = 2
BG = "#101413"
WHITE = "#f3f5ed"
TEXT = "#b5c1bb"
MUTED = "#9caaa3"
GRID = "#323c37"
ACCENT = "#ff955c"
BAND = "#173d36"
TARGET = "#a0b7ae"


@lru_cache(maxsize=48)
def face(size, weight="normal"):
    bold = weight == "bold"
    mono = weight == "mono"
    mac = "/System/Library/Fonts/Supplemental/"
    name = "Courier New Bold" if mono else "Arial Bold" if bold else "Arial"
    generic = "DejaVuSansMono" if mono else "DejaVuSans-Bold" if bold else "DejaVuSans"
    for path in (mac + name + ".ttf", generic + ".ttf"):
        try:
            return ImageFont.truetype(path, size * D)
        except OSError:
            continue
    raise RuntimeError("Install DejaVu Sans and DejaVu Sans Mono to render the demo")


def point(x, y):
    return (int(round(x * D)), int(round(y * D)))


class Sheet:
    def __init__(self, image):
        self.im = image
        self.draw = ImageDraw.Draw(image)

    def text(self, x, y, s, sz=18, color=TEXT, weight="normal", anchor="lm"):
        self.draw.text(point(x, y), s, font=face(sz, weight), fill=color, anchor=anchor)

    def line(self, points, color=GRID, width=1):
        self.draw.line(
            [point(*p) for p in points], fill=color, width=round(width * D), joint="curve"
        )

    def circle(self, x, y, r, fill=None, stroke=None, w=1):
        self.draw.ellipse(
            (point(x - r, y - r), point(x + r, y + r)),
            fill=fill,
            outline=stroke,
            width=round(w * D),
        )

    def arc(self, x, y, r, a, b, stroke, w=1):
        self.draw.arc((point(x - r, y - r), point(x + r, y + r)), a, b, stroke, round(w * D))


def radial(x, y, r, q):
    return x + math.sin(q) * r, y + math.cos(q) * r


class ReplayFigure:
    def __init__(self, record, model, data, score):
        self.r = record
        self.y = data["prediction_rad"]
        self.q = data["position_rad"]
        self.u = data["command_rad"]
        self.on = data["enabled"].astype(bool)
        self.error = (self.y - self.q) * 1000
        self.band = model.uncertainty["radius_rad"] * 1000
        self.mae = score["mae_rad"] * 1000
        self.last = len(self.q) - 1
        self.off = np.flatnonzero(self.on[:-1] & ~self.on[1:]) + 1
        self.maxerr = max(50, math.ceil(max(np.max(np.abs(self.error)), self.band) / 25) * 25)
        self.top = (
            math.ceil(
                max(1e-6, float(self.u.max()), float(self.q.max()), float(self.y.max())) * 2
            )
            / 2
        )
        self.low = (
            math.floor(
                min(-1e-6, float(self.u.min()), float(self.q.min()), float(self.y.min())) * 2
            )
            / 2
        )
        self.sheet = self.static()

    def x(self, i):
        return 521 + 706 * i / self.last

    def ymap(self, val):
        return 375 - (val - self.low) / (self.top - self.low) * 185

    def emap(self, e):
        return 515 - 70 * e / self.maxerr

    def static(self):
        art = Sheet(Image.new("RGB", (W * D, H * D), BG))
        # The mark uses two split shaft arcs and a free joint.
        art.arc(69, 54, 21, 157, 340, WHITE, 4)
        art.arc(69, 54, 21, -14, 143, ACCENT, 4)
        art.line([(51, 67), (84, 42)], WHITE, 3)
        art.circle(69, 54, 5, ACCENT)
        art.text(107, 54, "Motion ID", 30, WHITE, "bold")
        name = {
            "lift_and_drop": "Lift and release",
            "up_and_down": "Direction change",
            "sin_time_square": "Frequency sweep",
            "gait_hip": "Hip gait",
        }.get(self.r.family, "Hip servo")
        art.text(280, 55, name, 26, TEXT)
        art.text(
            1228,
            55,
            "Native MuJoCo    /    5 ms tick    /    ½× playback",
            20,
            WHITE,
            "normal",
            "rm",
        )
        art.line([(50, 101), (1230, 101)])
        art.text(51, 145, "MD-300 hip", 24, WHITE, "bold")
        art.text(
            51,
            178,
            f"{self.r.rig.payload_mass * 1e3:.0f} g payload    /    Kp {self.r.rig.kp:g}",
            18,
            TEXT,
        )
        art.line([(407, 131), (407, 603)], GRID)
        # Joint scale and vertical reference, positive on the right.
        for angle in range(-90, 91, 5):
            radius = 159 if angle % 30 == 0 else 154 if angle % 15 == 0 else 150
            a = math.radians(angle)
            art.line(
                [radial(222, 363, 145, a), radial(222, 363, radius, a)],
                TEXT if angle % 30 == 0 else "#53605a",
                1.6,
            )
        art.arc(222, 363, 145, 0, 180, GRID)
        art.line([(222, 360), (222, 502)], GRID)
        for angle in (-90, 0, 90):
            x, y = radial(222, 363, 174, math.radians(angle))
            if angle:
                x = 222 + math.copysign(151, angle)
                y -= 21
            art.text(x, y, str(angle) + "°", 15, TEXT, "normal", "mm")
        art.text(446, 145, "Angle", 23, WHITE, "bold")
        art.text(515, 145, "rad", 17, TEXT)
        for x, color, label in (
            (685, TARGET, "Goal"),
            (815, WHITE, "Measured"),
            (1000, ACCENT, "Predicted"),
        ):
            if label == "Goal":
                for j in (0, 14):
                    art.line([(x + j, 145), (x + j + 8, 145)], color, 2)
            else:
                art.line([(x, 145), (x + 23, 145)], color, 3)
            art.text(x + 34, 145, label, 18, color)
        spacing = 0.5 if self.top - self.low <= 3 else 1.0
        for a in np.arange(math.ceil(self.low / spacing) * spacing, self.top + 0.01, spacing):
            y = self.ymap(a)
            art.text(505, y, f"{a:.1f}", 15, TEXT, "mono", "rm")
            art.line([(521, y), (1227, y)], GRID)
        for i in range(1, int(self.r.duration) + 1):
            x = self.x(i / DT)
            art.line([(x, 190), (x, 375)], "#252f2a")
        art.text(446, 416, "Prediction error", 21, WHITE, "bold")
        art.text(620, 416, "mrad", 17, TEXT)
        art.text(
            1227,
            416,
            f"90% calibration band    ±{self.band:.1f} mrad",
            17,
            "#89cfba",
            "normal",
            "rm",
        )
        art.draw.rectangle(
            (point(521, self.emap(self.band)), point(1227, self.emap(-self.band))), fill=BAND
        )
        for a in (-self.maxerr, 0, self.maxerr):
            y = self.emap(a)
            art.text(505, y, f"{a}", 15, TEXT, "mono", "rm")
            art.line([(521, y), (1227, y)], GRID if a else "#60766b")
        for t in range(0, round(self.r.duration)):
            x = self.x(t / DT)
            art.text(x, 609, f"{t} s", 15, TEXT, "mono", "mm")
        art.text(1227, 609, f"{self.r.duration:.3f} s", 15, TEXT, "mono", "rm")

        def trace(data, mapper, color, width):
            art.line([(self.x(i), mapper(v)) for i, v in enumerate(data)], color, width)

        for i in range(0, self.last, 20):
            points = [
                (self.x(j), self.ymap(self.u[j]))
                for j in range(i, min(i + 12, self.last))
                if self.on[j]
            ]
            if len(points) > 1:
                art.line(points, TARGET, 2)
        trace(self.q, self.ymap, WHITE, 4)
        trace(self.y, self.ymap, ACCENT, 1.9)
        trace(self.error, self.emap, ACCENT, 1.7)
        for i in self.off:
            x = self.x(i)
            art.line([(x, 190), (x, 375)], "#9ab6ac", 1)
            art.text(x + 9, 205, "Drive off", 16, WHITE, "bold")
        art.line([(50, 640), (1230, 640)])
        art.text(51, 681, "One initial angle. Commands only after that.", 19, TEXT)
        art.text(1228, 681, f"Full-run MAE   {self.mae:.2f} mrad", 21, WHITE, "bold", "rm")
        return art.im

    def frame(self, i):
        art = Sheet(self.sheet.copy())
        x = self.x(i)
        top = 220 if any(6 <= x - self.x(edge) <= 82 for edge in self.off) else 190
        for a, b in ((top, 375), (445, 585)):
            art.line([(x, a), (x, b)], WHITE, 1)
        for y, col in (
            (self.ymap(self.q[i]), WHITE),
            (self.ymap(self.y[i]), ACCENT),
            (self.emap(self.error[i]), ACCENT),
        ):
            art.circle(x, y, 5, col, BG, 1.5)
        art.text(50, 236, f"{i * DT:05.3f} s", 28, WHITE, "mono")
        art.text(370, 236, "Drive on" if self.on[i] else "Drive off", 19, TEXT, "normal", "rm")
        # Measured arm and load, with the predicted centerline overlaid.
        cx, cy = 222, 363
        if self.on[i]:
            p = radial(cx, cy, 143, self.u[i])
            art.circle(*p, 5, BG, TARGET, 2)
        # Draw the mechanical side view about the shaft, down at zero.
        q = self.q[i]
        tip = radial(cx, cy, 123, q)
        arm = radial(cx, cy, 109, q)
        art.line([(cx, cy), arm], WHITE, 15)
        art.line([(cx, cy), arm], "#394840", 6)
        art.circle(*tip, 18, WHITE)
        art.circle(*tip, 10, BG)
        p = radial(cx, cy, 123, self.y[i])
        art.line([(cx, cy), p], ACCENT, 3)
        art.circle(*p, 5, ACCENT)
        art.circle(cx, cy, 24, BG, WHITE, 2)
        for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
            art.circle(*radial(cx, cy, 17, q + a), 2, TEXT)
        art.circle(cx, cy, 9, ACCENT)
        art.circle(cx, cy, 4, BG)
        art.text(51, 582, "Measured", 16, TEXT)
        art.text(51, 609, f"{self.q[i]:+.3f} rad", 21, WHITE, "mono")
        art.text(234, 582, "Predicted", 16, TEXT)
        art.text(234, 609, f"{self.y[i]:+.3f} rad", 21, ACCENT, "mono")
        return art.im.resize((W, H), Image.Resampling.LANCZOS)


def record(model, run, out):
    out.mkdir(parents=True, exist_ok=True)
    csvpath = out / "replay.csv"
    command = [
        "-m",
        "motion_id",
        "replay",
        str(model),
        str(run),
        "--backend",
        "mujoco",
        "--csv",
        str(csvpath),
    ]
    proc = subprocess.run(
        [sys.executable, *command], check=True, capture_output=True, text=True
    )
    stats = json.loads(proc.stdout)
    model_obj = Model.load(model)
    rec = Recording.load(run)
    with csvpath.open() as f:
        readings = list(csv.DictReader(f))
    data = {key: np.array([float(row[key]) for row in readings]) for key in readings[0]}
    np.testing.assert_allclose(
        np.mean(np.abs(data["position_rad"] - data["prediction_rad"])[1:]), stats["mae_rad"]
    )
    summary = dict(
        command=["python", *command],
        model_sha256=digest(model.read_bytes()),
        recording_sha256=digest(run.read_bytes()),
        output=stats,
        trace_sha256=digest(csvpath.read_bytes()),
    )
    (out / "capture.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig = ReplayFigure(rec, model_obj, data, stats)
    still = (int(fig.off[0]) + 38) if len(fig.off) else round(fig.last * 0.42)
    fig.frame(still).save(out / "replay.png")
    print(run.name, stats["mae_rad"], flush=True)
    return fig


def encode_movie(out, figures, ffmpeg):
    args = shlex.split(ffmpeg) + [
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        str(out / "motion-id.mp4"),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for fig in figures:
            indices = (
                np.linspace(0, fig.last, round(fig.r.duration * 2 * FPS) + 1)
                .round()
                .astype(int)
            )
            for index in indices:
                process.stdin.write(fig.frame(index).tobytes())
            print(fig.r.family, len(indices), "frames", flush=True)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ffmpeg", help="ffmpeg executable, omit for a static preview")
    a = parser.parse_args()
    if a.run.is_dir():
        figures = [
            record(a.model, a.run / (name + ".json"), a.out / name)
            for name in ("drop", "chirp", "gait")
        ]
    else:
        figures = [record(a.model, a.run, a.out)]
    if a.ffmpeg:
        encode_movie(a.out, figures, a.ffmpeg)
