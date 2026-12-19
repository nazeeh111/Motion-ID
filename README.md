# Motion ID

Turn a servo's recorded commands and angles into a model you can step in
**native MuJoCo** or **batched PyTorch**. Initialize once, then predict
motion using only the timed goals and drive-enable flags.

[![Motion ID. A measured and simulated 80 g pendulum during drive release. The residual plot shows when the prediction leaves the calibrated band.](docs/replay.png)](https://github.com/nazeeh111/Motion-ID/releases/download/v0.1.0/motion-id-demo.mp4)

[Watch the recorded replay](https://github.com/nazeeh111/Motion-ID/releases/download/v0.1.0/motion-id-demo.mp4) ·
[Download the interactive traces](https://github.com/nazeeh111/Motion-ID/releases/download/v0.1.0/replay.html) ·
[Get v0.1.0](https://github.com/nazeeh111/Motion-ID/releases/tag/v0.1.0)

The first model covers the **MangDang MD-300-150 hip servo**, a 12 V position
controller and a known vertical pendulum. The public example comes from
physical recordings. The visualization shows a reconstruction. No policy
has been transferred to hardware.

## Try it on a held-out recording

From a checkout, use Python 3.10 or newer. The core only needs NumPy.

```sh
python -m pip install .
motion-id replay models/md300-hip.json examples/hip/drop.json --csv trace.csv
```

Expect **0.01402 rad MAE** over 1,196 post-initial ticks. The CSV includes
the measured trajectory, prediction and empirical interval. In this run the
drive cuts out at 2 s. The simulator has to predict the fall and settling
without seeing another measured angle.

```sh
python examples/rebuild.py
motion-id replay local/servo.json examples/hip/validation.json
```

This offline walkthrough fits three runs, uses one separate run to show
uncertainty calibration and scores a 5.98 s reversal. Expect about 0.00705
rad MAE. The release model uses a larger calibration set. To rebuild it
from the public ZIP with a C99 compiler on Linux or macOS, run

```sh
motion-id fetch local/md300_logs.zip
python examples/refit_release.py local/md300_logs.zip local/rebuilt --fast
```

## What won

The [training-only refit of Rhoban BAM M3](models/md300-hip.json) won
[validation](results/selection.json). It is the default. The extended model
is available with `--variant motion`. The test set contains 28 recordings at
a withheld gain and 64 recordings from two entirely unseen motion families.

| Free-running position error | All 92 runs | Sweep | Gait |
| --- | ---: | ---: | ---: |
| **BAM M3 refit** | **14.08 mrad** | 14.69 | **15.72** |
| Extended model | 17.75 mrad | 20.01 | 20.36 |
| MuJoCo SysID | 18.96 mrad | 20.75 | 17.50 |
| Nominal MuJoCo | 21.99 mrad | **14.24** | 23.28 |
| Learned history model | 40.45 mrad | 58.43 | 42.83 |

The refit lowered mean error by 36% versus nominal. Nominal won the
frequency sweep and had slightly lower overall absolute endpoint drift.
The 90% band covered **81.3%** of test samples, averaged by trajectory.
BAM's distributed weights used overlapping recordings. Their results are
[reported separately](docs/results.md#published-priors).

With the same M3 parameters and calibration data, Motion ID's fused CPU
path ran **1.54× faster** than vectorized upstream BAM in a
[counterbalanced training experiment](results/paired.json). That is the
median paired wall-time ratio across 12 blocks with 128 environments.
The separate process timings varied substantially. [See all results,
memory measurements and limitations](docs/results.md).

## Use your own recording

Provide one file per run. CSV columns are `time_s,command_rad,enabled,position_rad`.
Use increasing timestamps, flags 0 or 1, and SI units. The
[rig JSON](examples/hip/rig.json) supplies gain and measured geometry.
The importer also accepts the supported raw MD-300 hip logs.

```sh
motion-id import examples/hip/lift.csv --rig examples/hip/rig.json -o lift.json
motion-id fit lift.json examples/hip/fit-*.json --budget 256 \
  --calibration examples/hip/calibration.json -o fit.json
motion-id export fit.json -o servo.json
motion-id replay servo.json examples/hip/validation.json
```

```python
from motion_id import Recording, fit, replay, score

train = Recording.load("examples/hip/fit-sine.json")
servo = fit([train], budget=128)
servo.export("one-run.json")
test = Recording.load("examples/hip/validation.json")
print(score(test, replay(servo, test))["mae_rad"])
```

Install `'.[native,learning]'` to step the same saved state in both backends.
The standard tensor path supports gradients. For CPU policy sampling,
`batch.hold_cpu(goal, ticks=4)` under `torch.no_grad()` applies one 20 ms
action through four 5 ms simulation ticks. The C path is opt-in. All
fitting and stepping runs locally, without an LLM.

## Go deeper

- [Start a batch, restore state and reset selected environments](docs/dynamics.md)
- [Inspect timing, loads, sensor assumptions and the Anchor-Lab assessment](docs/recordings.md)
- [Read the protocol](docs/protocol.md) or [reproduce the benchmark](docs/reproduction.md)
- [Plan an instrumented physical trial](docs/physical-trials.md)
- [Report an issue](https://github.com/nazeeh111/Motion-ID/issues)

Motion ID was previously called ActuatorFoundry. [Apache 2.0](LICENSE).
[Credits and data provenance](NOTICE).
