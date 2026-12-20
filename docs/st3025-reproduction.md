# Run the ST3025 comparison

The [experiment](st3025-results.md) uses a 12 V Waveshare pendulum,
distinct from the MD-300 rig. Each sweep is a recorded command sequence.
Neither implementation needs a network connection during simulation.

## One sweep, two models

Run the same unseen-gain recording at 200 Hz with both packaged models.

~~~sh
python -m pip install https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/motion_id-0.2.0-py3-none-any.whl
motion-id st3025 demo --csv m3.csv
motion-id st3025 demo --limited --csv limited.csv
~~~

Expect **1,198 predictions** after initialization. The gain-8, 528 g,
271 mm run is outside the discrete training gains. The CLI reports
**unseen_gain**. The shipped M3 fit has **31.93 mrad** MAE and a
344.14 mrad endpoint. The experimental fit has **23.97 mrad** MAE and
a 223.50 mrad endpoint. This is one prespecified example. M3 had the
lowest full-run MAE across all 57 primary trajectories.

[![ST3025 native replay and the corresponding endpoint and interval measurements](st3025-sweep.png)](https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/st3025-v0.2.0.mp4)

~~~python
from motion_id import st3025
from motion_id.st3025.experiment import sweep_candidate

plant, run = st3025.example()
for model in (plant, sweep_candidate()):
    q = st3025.replay(model, run)
    print(model.provenance["variant"], st3025.score(model, run, q))
plant.export("st3025.json")
~~~

Use **--backend mujoco** or **--backend torch** with the corresponding
dependencies installed. The core wheel needs only NumPy. The
[handoff example](../examples/state_handoff.py) runs from a checkout
with both backends installed.

~~~sh
python -m pip install '.[native,learning]'
python examples/state_handoff.py st3025
~~~

## Refit from original recordings

The archive is [public](https://github.com/i1Cps/duck_mini_pro_headless/releases/tag/st3025-bam-data-v1).
Only the fetch command downloads it. The refit command checks the ZIP,
the raw members and the resampled channel digests. It completes the
fit, exports JSON and reloads it before opening the held-out example.
Use **--fast** on macOS or Linux with a C99 compiler. Omit it for the
scalar path. The latter can take considerably longer.

~~~sh
motion-id st3025 fetch local/st3025.zip
motion-id st3025 refit local/st3025.zip --fast -o local/st3025.json --csv local/refit.csv
motion-id st3025 refit local/st3025.zip --fast --limited -o local/limited.json --csv local/experimental.csv
~~~

The result includes parameter equality and maximum prediction and
interval-radius differences against the release. Compiler and numerical
library choices can change optimizer trajectories. Save a different
fit separately. The calibration has 29 fit and 13 interval runs. The
example never enters either set.

## A smaller offline calibration

From the repository or source archive, use **python -m pip install .**.
The included development subset keeps three complete fit, two interval
and one validation recording. Use the recommended M3 fit for general
replay. No small-example score is used in the published comparison.

~~~sh
motion-id st3025 fit examples/st3025/fit-*.json --calibration examples/st3025/calibration-*.json --budget 128 --fast -o small.json
motion-id st3025 export small.json -o portable.json
motion-id st3025 replay portable.json examples/st3025/validation-0.json --csv small.csv
~~~

Supply one [raw JSON](st3025-method.md#what-was-recorded) or one CSV per
acquisition. For CSV use columns **time_s,command_rad,enabled,position_rad**
in this order. Set enabled to 0 or 1. Use strictly increasing times with
no gap over 10 ms. The rig specifies masses in kg, arm length in m,
proportional gain and header voltage in volts. The included
[example rig](../examples/st3025/rig.json) describes one specific run.
Use measured settings for other data.

~~~sh
motion-id st3025 import input.csv --rig my-rig.json --family custom -o run.json
motion-id st3025 import raw.json -o second.json
~~~

For Python choose the variant explicitly. The CLI fit defaults to
**bam-m3**. The low-level function retains the **limited** default used
during development. The optional **weighted-m3** and **limited** fits
require two high-travel fit acquisitions. A fit without calibration
produces a point model without prediction intervals.

~~~python
from pathlib import Path
from motion_id import st3025

folder = Path("examples/st3025")
def recordings(pattern):
    return [st3025.Recording.load(p) for p in sorted(folder.glob(pattern))]

model = st3025.fit(recordings("fit-*.json"),
                   calibration=recordings("calibration-*.json"),
                   variant="bam-m3", budget=128, fast=True)
model.export("plant.json")
restored = st3025.Model.load("plant.json")
run = st3025.Recording.load(folder / "validation-0.json")
y = st3025.replay(restored, run)
print(st3025.score(restored, run, y))
~~~

## Check and reproduce the evidence

The offline verifier uses NumPy. From an installed checkout run
**python -m bench.waveshare.verify**. It checks the manifest, source
hashes, calibration and timing receipts, decision, group scores, per-run
membership, intervention counts, backend tolerances and the bundled
sweep. To rerun on the original recordings use CPython 3.12, a C99
compiler, full Git history and the [pinned dependencies](../bench/requirements.txt).
Set limits before launching Python.

~~~sh
python -m pip install -c bench/requirements.txt '.[bench,demo]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q
git clone https://github.com/Rhoban/bam.git local/upstream-bam
git -C local/upstream-bam checkout --detach a3d02daa3d97c0af5736bc9f47b3209537db7141
export PYTHONPATH="$PWD/local/upstream-bam"
python -m bench.waveshare.freeze --git
motion-id st3025 fetch local/st3025.zip
python -m bench.waveshare.reproduce local/st-check --archive local/st3025.zip --traces
python -m bench.waveshare.verify local/st-check --traces
python -m bench.waveshare.diagnostics local/st3025.zip local/st-check
~~~

Use a new or empty destination. Omit **--git** for the source archive.
The replay uses the pinned fits and recorded timing evidence. It checks
the partition, reconstructs the choice on all nine validation runs and
runs every reference, with upstream BAM on both M3 variants. It generates
the full trajectory CSV, paired CSV, intervention checks, native and batch
parity and example model. The optional traces add independent checks of
every numerical score, the resampling ranges and the mode breakdown.
The last command generates post-test sensitivities separately. The test
entry point is **bench.waveshare.acquisitions**. The original standalone
evaluator predates the [stationary-pair audit](st3025-method.md#stationary-signals-discovered-at-import).

To repeat model fitting and measure the training workload on your own
host, use a **different** empty destination. Run each process serially
with the same thread limits. Timing measurements will differ by machine.
The final selection is for your own development directory and cannot
replace the sealed evidence.

~~~sh
for method in bam-m3 weighted-m3 limited
do
    python -m bench.waveshare.calibrate local/st3025.zip local/st-new "$method"
done
for method in nominal sysid learned
do
    python -m bench.waveshare.controls local/st3025.zip local/st-new "$method"
done
python -m bench.waveshare.timing local/st3025.zip local/st-new
for method in bam-m3 weighted-m3 limited
do
    python -m bench.waveshare.timing local/st3025.zip local/st-new --isolated "$method"
done
python -m bench.waveshare.select local/st3025.zip local/st-new
python -m bench.waveshare.check_validation local/st3025.zip local/st-new
~~~

## Recorded demo and viewer

With Pillow, the native backend and the reproduced traces, create the
sweep CSV and figures. Add **--ffmpeg ffmpeg** to encode a 15 s recording
with an H.264-capable FFmpeg. The combined viewer also needs the
[reproduced MD-300 directory](v02-reproduction.md#reproduce-every-comparison-from-the-public-recordings)
with traces and deployment evidence. Open the resulting HTML locally.
It carries the numerical comparisons inline and makes no network requests.

~~~sh
python -m bench.waveshare.demo local/st-check local/st-capture --ffmpeg ffmpeg
python -m bench.upgrade.trace local/check local/compare.html --waveshare local/st-check
node bench/upgrade/check_viewer.mjs local/compare.html
~~~

The Node check uses simulated controls and a canvas interface. It
checks navigation, plots, zoom, playback and metrics for all 338
recordings and 3,044 comparisons. It does not check browser rendering.
