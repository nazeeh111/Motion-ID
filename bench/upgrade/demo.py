"""Render real, uncorrected MuJoCo replays on the three declared stress cases."""

import argparse
import csv
import math
import shlex
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from motion_id import DT, Model, Recording, replay
from motion_id.records import digest

from ..demo import ACCENT, BG, GRID, TEXT, WHITE, D, Sheet, point, radial
from .deploy import retained_path
from .select import SELECTION
from .study import read, save
from .trace import summary

W, H, FPS = 1440, 810, 24
BLUE = "#a4cafa"
MINT = "#97d8c3"
BAND = "#204b41"
LINE = "#405049"
DIAL = "#25302c"
ORDER = ("side", "knee", "hip")
TITLES = {"side": "Side output", "knee": "Knee output", "hip": "Hip output"}


def sheet():
    return Sheet(Image.new("RGB", (W * D, H * D), BG))


def header(a, tag):
    a.arc(70, 52, 21, 157, 340, WHITE, 3.5)
    a.arc(70, 52, 21, -14, 143, ACCENT, 3.5)
    a.line([(52, 65), (85, 40)], WHITE, 3)
    a.circle(70, 52, 5, ACCENT)
    a.text(108, 52, "Motion ID", 30, WHITE, "bold")
    a.line([(282, 34), (282, 70)], LINE)
    a.text(312, 52, "Recorded commands   /   MuJoCo", 22)
    a.text(W - 52, 52, tag, 19, TEXT, anchor="rm")
    a.line([(52, 100), (W - 52, 100)], LINE)


def smaller(im):
    return im.resize((im.width // D, im.height // D), Image.Resampling.LANCZOS)


def dash(a, series, color, width):
    """Arc-length dashes keep fast motions legible."""
    span, left, on = 6.0, 6.0, True
    start = np.asarray(series[0])
    for xy in series[1:]:
        end = np.asarray(xy)
        length = float(np.linalg.norm(end - start))
        while length >= left:
            mid = start + (end - start) * (left / length)
            if on:
                a.line([start, mid], color, width)
            start, length, on, left = mid, length - left, not on, span
        if on and length:
            a.line([start, end], color, width)
        start = end
        left -= length


def key(a, x, y, name, color, dashed=False):
    if dashed:
        for offset in (0, 14):
            a.line([(x + offset, y), (x + offset + 9, y)], color, 2)
    else:
        a.line([(x, y), (x + 24, y)], color, 3)
    a.text(x + 36, y, name, 17, color)


class Scene:
    """The arm rotates by the recorded or predicted joint angle in radians."""

    def __init__(self, r, y, w, baseline, *, development=False):
        self.r = r
        self.axis = r.rig.output
        self.development = development
        self.q, self.u, self.y, self.b = r.position, r.command, y, baseline
        self.d = (y - self.q) * 1000
        self.e = (baseline - self.q) * 1000
        self.w = w * 1000
        self.last = len(r) - 1
        self.limit = 50 * math.ceil(max(50.0, *abs(self.d), *abs(self.e), *self.w) / 50)
        self.amplitude = (
            math.ceil(max(*abs(y), *abs(baseline), *abs(self.q), *abs(self.u)) * 2) / 2
        )
        self.static = self.prepare()

    def x(self, i):
        return 568 + 804 * i / self.last

    def ymap(self, y):
        return 302 - 92 * y / self.amplitude

    def z(self, v):
        return 564 - 82 * v / self.limit

    def prepare(self):
        a = sheet()
        st = self.axis == "st3025"
        if st:
            header(a, "ST3025    /    Frequency sweep    /    Held-out gain")
        else:
            i = ORDER.index(self.axis) + 1
            header(a, f"MD-300-150    /    Frequency sweep    /    0{i} of 03")
        a.line([(476, 128), (476, 676)], GRID)
        a.line([(52, 704), (1388, 704)], LINE)
        a.text(52, 153, "Waveshare ST3025" if st else TITLES[self.axis], 34, WHITE, "bold")
        label = "Hip study revisited" if self.axis == "hip" else "Fresh holdout"
        if self.development:
            label = "Validation preview"
        a.text(52, 195, label + "    /    Gain " + str(int(self.r.rig.kp)), 19, MINT)
        a.text(
            52,
            227,
            f"{1000 * self.r.rig.arm_length:.0f} mm arm    /    {1000 * self.r.rig.payload_mass:.2f} g load",
            18,
        )
        a.text(52, 616, "Measured", 17)
        a.text(254, 616, "Torque limit" if st else "Simulated", 17)
        key(a, 520, 143, "Measured", WHITE)
        key(a, 690, 143, "Torque limit" if st else "Motion ID v0.2", ACCENT)
        key(a, 900, 143, "M3 · shipped" if st else "Original M3", BLUE, True)
        key(a, 1064, 143, "Goal", TEXT, True)
        a.line([(1200, 143), (1224, 143)], BAND, 14)
        a.text(1236, 143, "90% interval", 17, MINT)
        a.text(520, 184, "Shaft angle   /   rad", 17, TEXT)
        a.text(520, 451, "Prediction error   /   mrad", 17, TEXT)
        a.text(1372, 451, "Final second", 15, TEXT, anchor="rm")
        for tick in range(0, round(self.last / 200)):
            x = self.x(tick * 200)
            for top, bottom in ((210, 394), (482, 646)):
                a.line([(x, top), (x, bottom)], DIAL)
            a.text(x, 675, f"{tick} s", 15, TEXT, anchor="mm")
        a.text(1372, 675, f"{self.r.duration:.3f} s", 15, TEXT, anchor="rm")
        for v in (-self.amplitude, 0, self.amplitude):
            y = self.ymap(v)
            a.line([(568, y), (1372, y)], LINE if not v else GRID)
            a.text(550, y, f"{v:g}", 16, TEXT, anchor="rm")
        # Pendulum scale. The model outputs angle relative to downward zero.
        x, y = 248, 350
        a.arc(x, y, 180, -16, 196, LINE, 1)
        for degree in range(-105, 106, 5):
            strong = degree % 30 == 0
            angle = math.radians(degree)
            a.line(
                [radial(x, y, 180, angle), radial(x, y, 164 if strong else 172, angle)],
                TEXT if strong else LINE,
                1.5 if strong else 1,
            )
        a.text(x, y + 202, "0", 16, TEXT, anchor="mm")
        for j in range(0, 170, 10):
            a.line([(x, y + j), (x, y + j + 4)], LINE)
        a.circle(x, y, 44, "#1b2420", LINE, 1.5)
        a.circle(x, y, 34, BG, LINE)
        for k in range(4):
            sx, sy = radial(x, y, 38, k * math.pi / 2 + math.pi / 4)
            a.circle(sx, sy, 2.6, "#74857c")
        # Full series are visible even at the beginning. The cursor and the
        # shaft always show the same recorded 5 ms sample.
        upper = [point(self.x(j), self.z(v)) for j, v in enumerate(self.w)]
        lower = [point(self.x(j), self.z(-v)) for j, v in enumerate(self.w)]
        a.draw.polygon([*upper, *lower[::-1]], fill=BAND)
        for v in (-self.limit, 0, self.limit):
            z = self.z(v)
            a.line([(568, z), (1372, z)], "#59746a" if not v else GRID)
            a.text(550, z, f"{v:g}", 16, TEXT, anchor="rm")
        for seq, transform, color, width, dashed in (
            (self.u, self.ymap, "#95a69d", 1.0, True),
            (self.q, self.ymap, WHITE, 4, False),
            (self.b, self.ymap, BLUE, 2, True),
            (self.y, self.ymap, ACCENT, 1.7, False),
            (self.e, self.z, BLUE, 2, True),
            (self.d, self.z, ACCENT, 2.5, False),
        ):
            points = [(self.x(j), transform(v)) for j, v in enumerate(seq)]
            if dashed:
                dash(a, points, color, width)
            else:
                a.line(points, color, width)
        x = self.x(self.last - 200)
        a.line([(x, 469), (1372, 469)], "#738980", 1.5)
        for pos in (x, 1372):
            a.line([(pos, 465), (pos, 473)], "#738980", 1.5)
        a.text(52, 734, "Replay time", 16)
        labels = [
            (
                292,
                "M3 endpoint" if st else "Original M3 endpoint",
                f"{abs(self.e[-1]):.1f} mrad",
                BLUE,
            ),
            (
                600,
                "Limited endpoint" if st else "v0.2 endpoint error",
                f"{abs(self.d[-1]):.1f} mrad",
                ACCENT,
            ),
            (
                912,
                "Limited coverage" if st else "v0.2 coverage",
                f"{np.mean(abs(self.d[1:]) <= self.w[1:]) * 100:.1f}%",
                MINT,
            ),
            (1160, "Initialization", "Once, at rest", WHITE),
        ]
        for pos, label, value, ink in labels:
            a.text(pos, 734, label, 16)
            a.text(pos, 770, value, 23, ink, "bold")
        self.crop = a.im.crop((32 * D, 256 * D, 464 * D, 588 * D))
        return smaller(a.im)

    def frame(self, i):
        frame = self.static.copy()
        art = Sheet(self.crop.copy())
        cx, cy = 248 - 32, 350 - 256
        for value, color, length, width in (
            (self.u[i], TEXT, 184, 2),
            (self.b[i], BLUE, 154, 3),
            (self.q[i], WHITE, 144, 12),
            (self.y[i], ACCENT, 144, 5),
        ):
            end = radial(cx, cy, length, value)
            if length == 184:
                art.line([radial(cx, cy, 165, value), end], color, 3)
                art.circle(*end, 4, color)
            else:
                art.line([(cx, cy), end], color, width)
                art.circle(*end, width + 2, color, BG, 1)
        art.circle(cx, cy, 17, "#26312c", TEXT, 2)
        art.circle(cx, cy, 7, ACCENT)
        frame.paste(smaller(art.im), (32, 256))
        # Draw the live numeric row at double resolution too.
        self.live_text(frame, 48, 632, f"{self.q[i]:+.3f} rad", WHITE)
        self.live_text(frame, 250, 632, f"{self.y[i]:+.3f} rad", ACCENT)
        self.live_text(frame, 48, 746, f"{i * DT:.3f} s", WHITE)
        draw = ImageDraw.Draw(frame)
        x = round(self.x(i))
        for top, bottom in ((204, 400), (478, 650)):
            draw.line([(x, top), (x, bottom)], "#d4e0d9")
        for y, color, radius in (
            (self.ymap(self.q[i]), WHITE, 6),
            (self.ymap(self.y[i]), ACCENT, 4),
            (self.z(self.e[i]), BLUE, 5),
            (self.z(self.d[i]), ACCENT, 5),
        ):
            y = round(y)
            draw.ellipse(
                [(x - radius, y - radius), (x + radius, y + radius)], fill=color, outline=BG
            )
        return frame

    @staticmethod
    def live_text(frame, x, y, text, color):
        a = Sheet(Image.new("RGB", (190 * D, 44 * D), BG))
        a.text(4, 22, text, 23, color, "mono")
        frame.paste(smaller(a.im), (x, y))


def wrapup(groups):
    art = sheet()
    header(art, "MD-300-150    /    Side and knee    /    Held-out results")
    art.text(52, 165, "How did the models compare?", 40, WHITE, "bold")
    art.text(
        52,
        222,
        "Each run starts once. The hip study informed development and is excluded here.",
        22,
    )
    for x, label, color in (
        (52, "Mean per recording", TEXT),
        (820, "Original M3", BLUE),
        (1084, "Speed curve", TEXT),
        (1356, "v0.2 · mixed M3", ACCENT),
    ):
        art.text(x, 300, label, 21, color, "bold", anchor="lm" if x == 52 else "rm")
    rows = (
        ("fresh-sweep", "abs_drift_rad", "Absolute endpoint error"),
        ("fresh-sweep", "final_second_mae_rad", "Last second MAE"),
        ("fresh", "mae_rad", "Whole-run MAE"),
        ("fresh", "coverage", "Coverage of 90% interval"),
        ("fresh", "width_rad", "Mean interval width"),
        ("fresh", "interval_score_rad", "Interval score"),
    )
    for i, (group, metric, label) in enumerate(rows):
        y = 359 + i * 56
        art.line([(52, y - 28), (1388, y - 28)], GRID)
        art.text(52, y, label, 21, WHITE)
        art.text(460, y, "47 sweeps" if group == "fresh-sweep" else "169 recordings", 18)
        for x, key, color in (
            (820, "legacy", BLUE),
            (1084, "profiled", TEXT),
            (1356, "selected", ACCENT),
        ):
            value = groups[group][key][metric]
            shown = (
                f"{value * 100:.2f}%" if metric == "coverage" else f"{value * 1000:.2f} mrad"
            )
            art.text(x, y, shown, 24, color, "mono", "rm")
    art.line([(52, 704), (1388, 704)], LINE)
    art.text(
        52,
        742,
        "The revised schedule replaces slow runs with sweeps. The two right columns use identical inputs.",
        20,
        WHITE,
    )
    art.text(
        52,
        776,
        "Original M3 uses the v0.1 acquisition rule. All three get the same total recording time and 1,024 fit evaluations.",
        17,
    )
    return smaller(art.im)


def capture(root, dest, axis):
    model_path = retained_path(root, axis)
    model = Model.load(model_path)
    method = model.provenance["chosen_method"]
    path = model_path.with_name(axis + "-sweep.json")
    r = Recording.load(path)
    if r.rig.kp != 40 or r.family != "sin_time_square" or not r.enabled.all():
        raise ValueError("Unexpected stress case")
    # The motor torque runs in the adapter, MuJoCo integrates every 5 ms.
    y = replay(model, r, backend="mujoco")
    w = model.radii(r, y)
    reference = Model.load(root / "models/v02" / (axis + "-legacy.json"))
    b = replay(reference, r)
    with np.load(
        root / "local/v02-traces" / (r.source_sha256 + ".npz"), allow_pickle=False
    ) as z:
        for x, k in (
            (r.position, "measured"),
            (r.command, "goal"),
            (r.enabled, "enabled"),
            (y, method),
            (w, method + "_radius"),
            (b, "legacy"),
        ):
            np.testing.assert_allclose(x, z[k], rtol=0, atol=1e-9)
        qgap = float(np.max(abs(y - z[method])))
        wgap = float(np.max(abs(w - z[method + "_radius"])))
    csvpath = dest / (axis + "-sweep.csv")
    with csvpath.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "time_s",
                "goal_rad",
                "drive",
                "measured_rad",
                "native_rad",
                "radius_rad",
                "original_schedule_rad",
            )
        )
        writer.writerows(
            zip(
                np.arange(len(r)) * DT,
                r.command,
                r.enabled.astype(int),
                r.position,
                y,
                w,
                b,
                strict=True,
            )
        )
    scene = Scene(r, y, w, b)
    scene.frame(round(scene.last * 0.92)).save(dest / (axis + "-sweep.png"))
    result = dict(
        axis=axis,
        source_sha256=r.source_sha256,
        recording_sha256=digest(path.read_bytes()),
        model_sha256=digest(model_path.read_bytes()),
        trace_sha256=digest(csvpath.read_bytes()),
        steps=scene.last,
        native_max_abs_rad=qgap,
        interval_max_abs_rad=wgap,
        native=summary(y, r.position, w),
        legacy=summary(b, r.position, reference.radii(r, b)),
    )
    print(axis, result["native"], flush=True)
    return scene, result


def video(dest, scenes, end, ffmpeg, name="motion-id-v0.2.0.mp4"):
    path = dest / name
    seconds = len(scenes) * 9 + 6
    args = shlex.split(ffmpeg) + [
        "-nostdin",
        "-nostats",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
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
        "16",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        with proc.stdin as stream:
            for scene in scenes:
                steps = np.rint(np.linspace(0, scene.last, 8 * FPS)).astype(int)
                for tick in steps:
                    frame = scene.frame(int(tick)).tobytes()
                    stream.write(frame)
                for _ in range(FPS):
                    stream.write(frame)
                print(scene.axis, "recorded", len(steps) + FPS, "frames", flush=True)
            last = end.tobytes()
            for _ in range(6 * FPS):
                stream.write(last)
        if proc.wait():
            raise RuntimeError("Video encoding failed")
    return dict(
        name=path.name,
        sha256=digest(path.read_bytes()),
        fps=FPS,
        frames=seconds * FPS,
        seconds=seconds,
        frame_size=[W, H],
        replay_s=8,
        endpoint_hold_s=1,
        summary_s=6,
    )


def run(root, dest, ffmpeg):
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Choose an empty capture directory")
    dest.mkdir(parents=True, exist_ok=True)
    table = read(root / "results/v02/deployment.json")
    if table["selection_sha256"] != digest((root / SELECTION).read_bytes()):
        raise ValueError("Source mismatch")
    scenes, rows = zip(*(capture(root, dest, axis) for axis in ORDER), strict=True)
    end = wrapup(table["groups"])
    end.save(dest / "comparison.png")
    report = dict(backend="mujoco", dt_s=DT, scenes=rows, groups=["fresh-sweep", "fresh"])
    if ffmpeg:
        report["movie"] = video(dest, scenes, end, ffmpeg)
    save(dest / "capture.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--ffmpeg", help="Optional FFmpeg with libx264, omit for still images")
    args = p.parse_args()
    run(args.root, args.destination, args.ffmpeg)
