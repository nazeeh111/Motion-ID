# Motion ID

Fit a servo model from **recorded commands and measured motion**. Initialize
once, then step it in native MuJoCo or batched PyTorch using just the
command and drive bit. The simulator runs locally without an LLM.

[![Motion ID replay. A real encoder trajectory and a MuJoCo prediction on a 257.13 g frequency sweep, with the residual and interval underneath.](docs/v02-sweep.png)](https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/motion-id-v0.2.0.mp4)

[Get v0.2.0](https://github.com/nazeeh111/Motion-ID/releases/tag/v0.2.0) ·
[Watch the 33 s replay](https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/motion-id-v0.2.0.mp4) ·
[Open the offline viewer](https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/compare.html) ·
[MD-300 results](docs/v02-results.md) · [ST3025 results](docs/st3025-results.md)

The release includes four calibrated outputs, two recording campaigns
and their test trajectories. The [offline viewer](https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/compare.html)
lets you inspect 338 complete runs and 3,044 comparisons, including
the cases where the proposed models lost. Download the file and open
it locally.

## Replay a real recording

Use Python 3.10 or later. The core needs only NumPy. The wheel includes
calibrated servos and complete example recordings. Run the example offline
after installation.

~~~sh
python -m pip install https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/motion_id-0.2.0-py3-none-any.whl
motion-id demo side --csv sweep.csv
~~~

Expect **28.42 mrad MAE** over 1,196 post-initial steps. This is the
heaviest side load at gain 40. The empirical 90% interval covers only
72.5% of this run. In the CSV, row k records the angle before applying
that row's command for the next 5 ms.

~~~python
from motion_id import replay
from motion_id.release import example, score

model, recording = example("knee")
prediction = replay(model, recording)
print(score(recording, prediction, model.uncertainty))
model.export("knee.json")
~~~

## What changed on the MD-300

**A better choice of calibration motions helped more than the new torque
curve.** On 47 fresh frequency sweeps, the retained M3 fit reduced mean
absolute endpoint error by 20.0% at equal total recording time. Four
sweeps replaced four slow reversals in the fit and three replaced three
in validation. We kept the estimator that won the joint accuracy and
coverage comparison.

| Free-running result | Original M3 schedule | Mixed M3 · shipped | Speed curve |
| --- | ---: | ---: | ---: |
| Sweep endpoint error | 71.58 mrad | **57.27 mrad** | 64.44 mrad |
| Sweep final-second MAE | 40.74 mrad | **35.60 mrad** | 40.60 mrad |
| MAE on 169 fresh runs | 16.52 mrad | **16.39 mrad** | 16.59 mrad |
| Coverage of a 90% interval | 87.87% | **88.14%** | 84.11% |
| Interval score, lower is better | 180.43 mrad | 178.56 mrad | **129.33 mrad** |

Mixed M3 and the speed curve use **identical data**. The
[pre-test choice](https://github.com/nazeeh111/Motion-ID/commit/8cf24222e9a3a530a004eea28a9a01302373a258)
was the speed curve. It gave narrower bands and better interval scores,
but lost on both primary targets. The release therefore uses the already
fitted mixed M3 control for side and knee. No test observations went back
into fitting. Hip retains the profiled model and is retrospective.

The schedule gain varies with the load. Its paired resampling range
for endpoint change spans zero, as does the small coverage gain. These
measurements cover one physical module per fresh output. They do not
establish generalization to another robot or hardware policy transfer.

[![All sweep pairs and six coverage groups. Mixed M3 wins 30 sweeps and loses 17.](docs/v02-pairs.png)](docs/v02-results.md)

At the same 128-environment actor-critic workload, the shipped side
and knee fits used 81.4% and 75.5% of the v0.1 implementation's CPU
time per sample. Isolated peak RSS was 195.4 and 203.6 MiB respectively.
[See actual throughput, memory and calibration costs](docs/v02-costs.md).

## A second test on the Waveshare ST3025

A torque-limited fit cut sweep endpoint error from **198.66 to 152.88
mrad** on 16 fresh sweeps, with lower final-second error on all 16.
Sweep coverage moved from 92.40% to 89.27% against a 90% target.
Both fits used the same recordings and 1,024 passes. The median paired
training CPU ratio was 1.011, inside the 1.05 limit.

**M3 remains the default.** Across 57 primary runs, the experimental fit
raised angle MAE by 16.7%, above the 5% limit. Mean coverage moved
from 96.50% to 84.00%. The small improvement in distance to 90% came
with substantial undercoverage, particularly on the unfamiliar family.
Results from the two campaigns are reported separately.

~~~sh
motion-id st3025 demo --csv st3025.csv
motion-id st3025 demo --limited --csv challenger.csv
~~~

[![Measured and predicted motion on a gain-8 ST3025 sweep at 528 g. The shaded area is the experimental interval.](docs/st3025-sweep.png)](https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/st3025-v0.2.0.mp4)

[Watch the 15 s replay](https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/st3025-v0.2.0.mp4) ·
[Compare the pairs and timing sensitivity](docs/st3025-results.md) ·
[Refit from raw recordings](docs/st3025-reproduction.md) ·
[Check the controller and units](docs/st3025-method.md)

## Fit, export and replay

For the full refit, fetch the verified [public recordings](https://github.com/mangdangroboticsclub/bam/releases/tag/md300-data-v1).
The command fits from scratch, reloads the exported JSON and compares
the example rollout with the released plant and the encoder reading.
Use **--fast** with a C99 compiler on macOS or Linux, or omit it for the
slower NumPy and Python path.

~~~sh
motion-id fetch local/md300_logs.zip
motion-id refit side local/md300_logs.zip --fast -o local/rebuilt.json --csv local/refit.csv
~~~

A checkout also contains a small offline example. Use **python -m pip
install .** from its root and run the following commands.

~~~sh
motion-id import examples/hip/lift.csv --rig examples/hip/rig.json -o lift.json
motion-id fit lift.json examples/hip/fit-*.json --calibration examples/hip/calibration.json --budget 256 -o fit.json
motion-id export fit.json -o servo.json
motion-id replay servo.json examples/hip/validation.json --csv trace.csv
~~~

For your own MD-300 recordings, supply one raw JSON or one SI CSV per
complete run. Use **time_s, command_rad, enabled, position_rad** in
that order and provide the [measured rig](examples/side/rig.json) for
CSV. Keep fitting, band calibration and testing on distinct acquisitions.
A fit without calibration has no uncertainty interval. The exported model
records the time step, operating ranges, source hashes and initial state.

Use **motion_id.release.fit** for the recommended MD-300 policy. The
low-level **motion_id.fit** retains the experimental automatic rule,
which selects the speed curve when two sufficiently fast runs and enough
budget are present. **motion_id.example** exposes that frozen candidate.
Use **motion_id.release.example** for the retained version. The CLI
defaults to the retained model. Add **--profiled** to demo or refit
to inspect the original candidate.

## Simulate and train

From a checkout, install the backend extras and try a state handoff.

~~~sh
python -m pip install '.[native,learning]'
python examples/state_handoff.py side
python examples/state_handoff.py st3025
~~~

The example moves a running MuJoCo model into two PyTorch environments,
resets one and resumes the other in MuJoCo. The tensor path supports
piecewise gradients. For CPU sampling under **torch.no_grad()**, the
optional fused path applies one control through four 5 ms ticks.
[State, equations and limits](docs/dynamics.md) · [Speed curve and uncertainty](docs/v02-method.md).

## Reproduce and inspect

- [Repeat the split, calibration, timing and held-out comparisons](docs/v02-reproduction.md)
- Inspect the [MD-300 pairs](results/v02/paired-runs.csv) and [ten predictors](results/v02/trajectories.csv)
- Inspect the [ST3025 pairs](results/st3025/paired-runs.csv) and [six predictors](results/st3025/trajectories.csv)
- [Check the recording assumptions, mechanics, sensing and Anchor-Lab assessment](docs/recordings.md)
- [Plan independent physical tests](docs/physical-trials.md)
- [Read the original hip study](docs/results.md) · [Report an issue](https://github.com/nazeeh111/Motion-ID/issues)

Motion ID was previously called ActuatorFoundry.
[Apache 2.0](LICENSE) · [Data, model and code credits](NOTICE)
