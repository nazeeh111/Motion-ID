"""Run the pinned ST3025 study, retaining four distinct stationary acquisitions."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from motion_id.fit import _disjoint
from motion_id.records import digest

from ..upgrade.study import save
from .plan import TEST
from .study import Study

# Only these two signal digests recur. Each is a constant, unpowered pair.
PAIRS = {
    "c8b6f1e559e3f558276e3a527b000b6dabb81514bfb6e570808c093c2bfbcb5a": 16,
    "0a6656ed986f9599af42fa2f5657932cd1a1e4d207a61342c4b239ab9f7228e8": 4,
}


def audit(rows, runs):
    seen = defaultdict(list)
    active = []
    for row, r in zip(rows, runs, strict=True):
        if r.source_sha256 != row["source"]:
            raise ValueError("Inconsistent recording order")
        key = digest(r.position.tobytes() + r.command.tobytes() + r.enabled.tobytes())
        seen[key].append(row)
        if row["role"] != "passive":
            active.append(r)
        elif r.enabled.any() or row["family"] != "nothing":
            raise ValueError("Powered passive recording")
        if key in PAIRS and (
            row["role"] != "passive" or np.ptp(r.position) or np.ptp(r.command)
        ):
            raise ValueError("Unexpected motion in stationary pair")
    _disjoint(active)
    repeats = {k: v for k, v in seen.items() if len(v) > 1}
    if (
        len({r.source_sha256 for r in runs}) != 135
        or len(active) != 108
        or set(repeats) != set(PAIRS)
    ):
        raise ValueError("Unexpected repeat or incomplete panel")
    for k, v in repeats.items():
        if sorted((r["rank"], r["kp"]) for r in v) != [(0, PAIRS[k]), (1, PAIRS[k])]:
            raise ValueError("Unexpected stationary pair")
    return dict(
        unique_sources=len(runs),
        unique_signals=len(seen),
        distinct_non_passive=len(active),
        stationary_passive_pairs={k: [r["source"] for r in v] for k, v in repeats.items()},
    )


class Acquisitions(Study):
    def testing(self, root):
        from .freeze import verify_seal

        verify_seal(root)
        # Keep the pinned import, source, metadata and timing checks. Read the
        # passive files individually so _disjoint does not discard stationary runs.
        main = self._read([row for row in self.rows if row["role"] != "passive"])
        records = {r.source_sha256: r for r in main}
        for row in self.rows:
            if row["role"] == "passive":
                (r,) = self._read([row])
                records[row["source"]] = r
        all_runs = [records[row["source"]] for row in self.rows]
        self.report = audit(self.rows, all_runs)
        return [records[row["source"]] for row in self.rows if row["role"] in TEST]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["audit", "evaluate", "parity", "package"])
    p.add_argument("--traces", action="store_true")
    args = p.parse_args()
    s = Acquisitions(args.archive)
    if args.action == "audit":
        s.testing(args.root)
        save(args.root / "results/st3025/acquisitions.json", s.report)
        print(s.report)
    elif args.action == "evaluate":
        from .evaluate import run

        run(s, args.root, traces=args.traces)
    elif args.action == "parity":
        from .parity import run

        run(s, args.root, False)
    else:
        from .examples import package

        package(s, args.root)


if __name__ == "__main__":
    main()
