"""Draw all 47 sweep pairs and the six fresh strata with their actual coverage."""

import argparse
import math
from pathlib import Path

from ..demo import ACCENT, GRID, TEXT, WHITE
from .demo import BLUE, LINE, MINT, header, sheet, smaller
from .pairs import pairs
from .study import read


def draw(root, dest):
    rows = [r for r in pairs(root) if r["role"] == "sweep" and r["cohort"] == "fresh"]
    report = read(root / "results/v02/deployment.json")
    groups = report["groups"]
    if len(rows) != 47:
        raise ValueError("Expected the 47 fresh pairs")
    wins = sum(r["v02_minus_legacy_endpoint_mrad"] < 0 for r in rows)
    a = sheet()
    header(a, "MD-300-150    /    Fresh side and knee tests")
    a.text(52, 150, f"Lower endpoint error on {wins} of {len(rows)} sweeps", 28, WHITE, "bold")
    a.text(52, 192, "Both axes show mrad on the same log(1 + error) scale.", 17)
    a.text(744, 150, "How often did the 90% band cover?", 28, WHITE, "bold")
    a.text(744, 192, "Mean coverage per recording, grouped by output and test.", 17)
    a.line([(691, 132), (691, 721)], GRID)
    left, top, size = 142, 254, 400

    def u(v):
        return size * math.log1p(v) / math.log1p(800)

    def xy(x, y):
        return (left + u(x), top + size - u(y))

    for k in [0, 2, 5, 15, 50, 150, 400, 800]:
        x, y = xy(k, k)
        a.line([(left, y), (left + size, y)], GRID)
        a.line([(x, top), (x, top + size)], GRID)
        a.text(x, top + size + 23, str(k), 15, TEXT, anchor="mm")
        a.text(left - 16, y, str(k), 15, TEXT, anchor="rm")
    a.text(left - 4, 226, "v0.2    /    Mixed M3", 17, ACCENT)
    a.text(left + size / 2, 712, "Original schedule    /    M3", 17, BLUE, anchor="mm")
    a.line([xy(0, 0), xy(800, 800)], "#89978e", 1.5)
    a.text(160, 277, "Higher error", 16, BLUE)
    a.text(514, 630, "Lower error", 16, ACCENT, anchor="rm")
    for row in rows:
        old = row["legacy_endpoint_mrad"]
        new = row["v02_endpoint_mrad"]
        x, y = xy(old, new)
        ink = ACCENT if new < old else BLUE
        a.circle(x, y, 5.5, ink, "#101413", 1)
    a.line([(744, 237), (1380, 237)], LINE)
    x0 = 1002

    def scale(number):
        return x0 + (number - 70) * 10

    for v in (70, 80, 90, 100):
        x = scale(v)
        a.line([(x, 251), (x, 661)], MINT if v == 90 else GRID, 1.5 if v == 90 else 1)
        a.text(x, 688, f"{v}%", 15, MINT if v == 90 else TEXT, anchor="mm")
    for i, (k, title) in enumerate(
        (
            ("side-sweep", "Side sweep"),
            ("knee-sweep", "Knee sweep"),
            ("side-family", "Side abduction"),
            ("knee-family", "Knee gait"),
            ("side-gain", "Side, other gain 120"),
            ("knee-gain", "Knee, other gain 120"),
            ("fresh", "All fresh runs"),
        )
    ):
        y = 273 + i * 59
        row = groups[k]["selected"]
        cov = row["coverage"] * 100
        if not 70 <= cov <= 100:
            raise ValueError("Coverage outside chart")
        if i == 6:
            a.line([(744, y - 30), (1380, y - 30)], LINE)
        a.text(744, y, title, 18, WHITE)
        a.text(968, y, str(row["runs"]), 16, TEXT, "mono", "rm")
        a.line([(scale(90), y), (scale(cov), y)], "#6f8781", 3)
        a.circle(scale(cov), y, 7, ACCENT, "#101413", 1)
        a.text(1380, y, f"{cov:.1f}%", 18, WHITE, "mono", "rm")
    a.text(968, 218, "Runs", 14, TEXT, anchor="rm")
    a.line([(52, 744), (1388, 744)], LINE)
    a.text(
        52,
        775,
        "Points above the diagonal are regressions. Both schedules use the same total signal time. Hip data are excluded.",
        18,
    )
    smaller(a.im).save(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    draw(args.root, args.out)
