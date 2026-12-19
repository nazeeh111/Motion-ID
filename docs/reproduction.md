# Reproduce the evidence

> This page covers the previous hip study in [v0.1.0](https://github.com/nazeeh111/Motion-ID/tree/v0.1.0). See the [v0.2 reproduction](v02-reproduction.md) for all three outputs.

Start from the repository root. The Git release and its source distribution
carry the public examples, fitted candidates and evaluation scripts. The
smaller wheel carries only the library, CLI, fast kernel and licenses.
The core uses NumPy. For the complete experiment use CPython 3.12, a C99
compiler available as `cc`, and macOS or Linux.

## Fit without downloading a dataset

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/rebuild.py
motion-id replay local/servo.json examples/hip/validation.json --csv local/trace.csv
```

The script fits three complete recordings. Its one-trajectory calibration
band is illustrative. For the release experiment, 48 recordings fit the
parameters and 19 other recordings calibrate the interval. The fitted
parameters depend only on the fit partition. The selection uses nine
validation recordings.

## Check or repeat the full experiment

```sh
python -m pip install -c bench/requirements.txt '.[bench,anchor,demo]'
python -m pytest -q
motion-id fetch local/md300_logs.zip
python -m bench.reproduce local/check --archive local/md300_logs.zip --score-only
python -m bench.reproduce local/new --archive local/md300_logs.zip
```

Use a fresh output directory for each invocation. The first run copies
the published candidates, verifies each report and digest, selects by
validation, recalibrates uncertainty, scores all held-out trajectories,
checks backend parity and independently reconstructs aggregate errors.
The second repeats fitting, adds the sensitivity and calibration-effort
studies, trains policies in isolated processes and runs the counterbalanced
timing comparison. The driver sets thread limits before launching each
process. If the archive argument is omitted the driver retrieves the
[public ZIP](https://github.com/mangdangroboticsclub/bam/releases/tag/md300-data-v1).
The exact digest, input selection and all transformations are in the
[recording card](recordings.md) and [split manifest](../bench/split.json).

Outputs in the new directory have the same structure as the repository.

| File | Purpose |
| --- | --- |
| `results/audit.json` | Raw clock, geometry and split checks |
| `results/fit-*.json` | Fit membership, candidate digest, CPU time, elapsed time, memory and budgets |
| `results/selection.json` | Validation metrics and frozen input digests |
| `models/md300-hip.json` | Selected executable model with calibration membership and limits |
| `results/trajectories.csv` | Individual held-out predictions summarized by recording and method |
| `results/summary.json` | Means, tails and paired differences by test group |
| `results/uncertainty.json` | Calibrated radii and target, one per method |
| `results/parity.json`, `results/policy-parity.json` | State and numerical checks |
| `results/policy-*.json`, `results/paired.json` | Timing blocks, learning traces and parameter updates |
| `results/effort.json`, `results/sensitivity.json` | Data budgets and confounding factors |

The original reference environment used existing scientific runtimes and
matching upstream sources because package-index access was unavailable.
The direct package versions are recorded in [bench/requirements.txt](../bench/requirements.txt).
BAM was run from [a3d02da](https://github.com/Rhoban/bam/commit/a3d02daa3d97c0af5736bc9f47b3209537db7141).
The [difference from v1.2.0](https://github.com/Rhoban/bam/compare/v1.2.0...a3d02daa3d97c0af5736bc9f47b3209537db7141)
is README-only. The pins cover direct dependencies. Transitive
versions can vary by platform. Changes in numerical libraries, clocks,
scheduling and hardware can change optimizers and timing. Compare trajectories
and uncertainty before drawing conclusions from an exact weight difference.

### Inspect individual stages

The following commands write results relative to the current directory.
Run them in a disposable checkout if you want to preserve reference results.
Do not compare a changed model with the old report.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
motion-id prepare local/md300_logs.zip data
python -m bench.audit local/md300_logs.zip
python -m bench.check_results
python -m bench.parity
python -m bench.paired
```

Use `python -m bench.train METHOD` for an individual fit. The method names
are `sysid`, `learned`, `bam-m3` and `motion`. A full rerun needs all four.
Run `python -m bench.evaluate select` before `python -m bench.evaluate test`.
The scoring stage stops if a retrain changes a candidate. A different
winner without a portable two-backend implementation requires a new adapter.
The code never silently substitutes a runner-up.

### Record a trace

```sh
python -m bench.demo models/md300-hip.json examples/hip local/demo --ffmpeg ffmpeg
python -m bench.trace local/replay.html
```

The directory argument selects the three test examples. A single JSON path
records just that replay. The recorder invokes the installed CLI with the native MuJoCo backend,
records measured and predicted angles to CSV, checks MAE against the
CLI output and renders the traces. It needs Pillow, Arial or DejaVu Sans
and FFmpeg with libx264. Omitting the FFmpeg argument creates only the
still and data. The standalone HTML figure embeds three public recordings
and runs offline after generation. Its model selector uses the five matched
paths. The displayed samples come from the corresponding full rollouts.

### Build

Run `uv build` to build the source package and a platform-independent wheel.
The optional C path compiles on request at runtime. For dependency checks,
install the resulting wheel into an empty environment and run
`motion-id --version`. For release integrity compare the downloaded asset
hashes to the GitHub release checksum file.

## Refit just the selected servo

The following command reads the original 48 fit and 19 calibration runs.
It refits from the declared seed and optimizer budget, writes and reloads
the model, and exports a comparison CSV for each of the three public
test cases. It checks membership and records both angular error and the
distance to the shipped predictions.

```sh
python examples/refit_release.py local/md300_logs.zip local/refit --fast --backend mujoco
```

The data and score checks also run with `--backend scalar` for a core-only
installation. The release model adds the archive and model-selection record
to the fit metadata. Use the parameter and prediction comparisons in `report.json`.
