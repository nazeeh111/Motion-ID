# Reproduce Motion ID v0.2.0

The wheel contains the retained MD-300 models, experimental profiles,
the fitted ST3025 pair and four full example sweeps. This page covers
the MD-300. Use the [ST3025 instructions](st3025-reproduction.md) for
the independent comparison and combined viewer.
A checkout or the source distribution adds the smaller example fit, all
baseline models, calibration reports, per-run scores and benchmark code.
Everything runs locally. The replay and optimizer have no language model
or network dependency.

## First minute with the wheel

Use Python 3.10 or later and NumPy. For an offline installation, place
NumPy in the environment first. Install the wheel from the [GitHub
release](https://github.com/nazeeh111/Motion-ID/releases/tag/v0.2.0).

~~~sh
python -m pip install https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/motion_id-0.2.0-py3-none-any.whl
motion-id --version
motion-id demo side --csv side.csv
motion-id demo knee --csv knee.csv
motion-id demo hip --csv hip.csv
~~~

At row zero the measured and predicted angle agree by construction.
The goal on row k drives the step ending on row k+1. Each CSV includes
commands, drive state, observed and predicted angle and interval bounds.
No later label enters the rollout. The hip is retrospective. For the originally selected speed-curve
candidate, add **--profiled** to either demo or refit. Each example
is the largest added inertia at gain 40 for its output, chosen before scoring.
These stress cases illustrate individual runs. Use the [full comparison](v02-results.md)
to assess the method.

## Rebuild a model and compare with the example

Use a C99 compiler named **cc** on macOS or Linux for the fast objective.
Omit the fast switch to run the slower Python equivalent. Archive fetch
checks SHA-256 before saving and also verifies an existing file.

~~~sh
motion-id fetch local/md300_logs.zip
motion-id refit side local/md300_logs.zip --fast -o local/side.json --csv local/rebuilt.csv
~~~

The refit reads raw training and calibration members from the
[public recording archive](https://github.com/mangdangroboticsclub/bam/releases/tag/md300-data-v1).
It verifies the raw files, rig values and resampled signal digests. Only
the data listing, method, seed and budget come from the shipped model.
There is no initialization from its fitted parameters. After fitting, the
command writes and reloads the model, opens the held-out example and
compares angle and interval trajectories against the release. Use
**parameters_match** and both maximum differences to inspect agreement.
Rebuilt provenance records the new calibration. It does not claim a new
validation decision or inherit the published validation scores.

Repeat with knee and hip. For native testing, install the native extra
or MuJoCo and pass the backend flag. The learning extra supplies PyTorch.

~~~sh
motion-id refit knee local/md300_logs.zip --fast --backend mujoco -o local/knee.json
motion-id demo knee --backend torch
~~~

## From a clean repository

Use CPython 3.12 for the full experiment. The basic checks below require
no raw archive. The small offline tutorial uses four fit runs and two band
calibration runs. It illustrates the API with a lower budget. Its model
does not represent the full experiment.

~~~sh
git clone --branch v0.2.0 https://github.com/nazeeh111/Motion-ID.git
cd Motion-ID
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m bench.upgrade.verify_release
mkdir -p local
motion-id fit examples/side/fit-*.json --calibration examples/side/cal-*.json --budget 256 --fast -o local/small.json
motion-id export local/small.json -o local/portable.json
motion-id replay local/portable.json src/motion_id/assets/side-sweep.json --csv local/small.csv
~~~

The NumPy-only verifier reads the official receipts. It checks the
pre-test hashes, calibration membership, costs, paired timing data and
the full trajectory matrix. It recomputes group summaries and paired
resampling ranges from the CSV, and checks the interval identity, parity
limits and intervention counts. This checks the evidence already on disk.
The next step reruns inference against the raw data.

## Reproduce every comparison from the public recordings

~~~sh
python -m pip install -c bench/requirements.txt '.[bench,demo]'
python -m pytest -q
motion-id fetch local/md300_logs.zip
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m bench.upgrade.design local/md300_logs.zip
python -m bench.upgrade.freeze --git
python -m bench.upgrade.reproduce local/check --archive local/md300_logs.zip --validation --full --traces
python -m bench.upgrade.deploy local/md300_logs.zip local/check
python -m bench.upgrade.deploy local/md300_logs.zip local/check --parity
python -m bench.upgrade.pairs local/check
python -m bench.upgrade.verify_release local/check
~~~

Use a **new output directory** for each reproduction. The reproduce command first verifies
the frozen artifacts and rebuilds the split from source metadata. It
recomputes the validation decision and replays all methods, including
upstream BAM, on all 254 test runs. It checks every group against the
published summary. Full mode additionally runs native and tensor backend
comparisons, interventions on every post-initial label and on future
commands, and the clock and geometry audit. The trace option retains
numerical arrays for the interactive comparison. Without these switches
the default run still rescores the held-out set. To repeat the original
hip diagnostic separately, use the following command.

~~~sh
python -m bench.upgrade.diagnosis local/md300_logs.zip local/check
~~~

The history check requires the pre-test commit in the local Git clone.
Omit **--git** for a source distribution or shallow clone. The code and
models must still match the pinned manifest. Exact upstream files are
checked against [Rhoban BAM](https://github.com/Rhoban/bam/tree/a3d02daa3d97c0af5736bc9f47b3209537db7141).
If a packaged distribution has different bytes, use that source checkout
on the import path. The reference run used that exact checkout and
preinstalled numerical runtimes. [Direct dependencies](../bench/requirements.txt)
pin the versions used. Last-bit differences can arise from compilers,
BLAS and platform changes. Keep a changed result as a distinct experiment.

## Repeat the training and timing study

Timing and fit measurements depend on the machine. To start with empty
models, prepare an isolated environment for the actual v0.1 wheel and
obtain the matching code for the training reference.

~~~sh
git clone --depth 1 --branch v0.1.0 https://github.com/nazeeh111/Motion-ID.git local/old
python3.12 -m venv local/reference
local/reference/bin/python -m pip install -c bench/requirements.txt https://github.com/nazeeh111/Motion-ID/releases/download/v0.1.0/motion_id-0.1.0-py3-none-any.whl
python -m bench.upgrade.retrain local/refits --archive local/md300_logs.zip --v01-python local/reference/bin/python --v01-checkout local/old
~~~

The driver sets single-thread limits before starting each worker. It
fits all candidates, runs the original wheel with isolated imports,
calibrates controls in separate processes and times policy training.
It leaves a separate validation decision under **local/refits**. Keep
these machine-specific results distinct from the public pre-test record.
The [method](v02-method.md) describes the CPU and memory gates, the
development pilot and the measurement order. The score runner requires
the original public decision. Deployment is a separate step that records
retention of the mixed M3 control on the two fresh outputs. To compare an individual new fit with an
example, use the normal replay CLI.

## Generate the media

After reproducing the full comparison with traces, extract the three
predeclared examples and render the local viewer. An FFmpeg build with
libx264 can also encode the 33-second silent recording. Omitting the
FFmpeg switch produces stills and CSV files.

~~~sh
python -m bench.upgrade.examples local/md300_logs.zip local/check/src/motion_id/assets
python -m bench.upgrade.figure local/check local/pairs.png
python -m bench.upgrade.trace local/check local/compare.html
python -m bench.upgrade.demo local/check local/capture --ffmpeg ffmpeg
~~~

The paired CSV has one row per recording. It gives the speed-curve result
minus matched M3, and the released result minus original-schedule M3. The coverage change is in percentage
points. With Node.js, the following test exercises the actual JavaScript
handlers using simulated controls and a canvas that checks coordinates.

~~~sh
node bench/upgrade/check_viewer.mjs local/compare.html
~~~

Open the standalone HTML locally. It embeds all input, measurement and
prediction curves. Data use integer increments after rounding each
coordinate to the nearest microradian. The source table and statistics
retain their numerical precision. Movie frames interpolate no observations.
Each scene advances through the 5 ms data on a 24 fps video clock, shows
about six seconds of physical motion in eight seconds and holds the
endpoint for one second. The final six seconds summarize the fresh runs.
The angle overlay depicts reconstructed motion from the recorded encoder
and simulator. It is not camera footage of a hardware trial.
