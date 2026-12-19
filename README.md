# Motion ID

Fit a servo from recorded commands and joint angles. Run the same model in
native MuJoCo or in a differentiable batch of PyTorch environments.

The first supported device is the **MangDang MD-300-150 hip output**, driving
a vertical pendulum under 12 V position control. This is a simulation and
identification library. No physical policy transfer has been tested.

## Try a real recording

From a checkout on Python 3.10 or newer, install the core and fit the offline example.

```sh
python -m pip install .
python examples/rebuild.py
motion-id replay local/servo.json examples/hip/validation.json --csv local/trace.csv
```

This calibrates on three public runs, estimates an illustrative interval from
one more, then predicts a separate 5.98 s reversal recording starting from
one measured angle. Expect about 0.0063 rad mean absolute error on this
example. The example is a small validation case. See the [evaluation
plan](docs/protocol.md) for the much larger family holdout.

For a faster search on Linux or macOS, pass `--fast` to compile the bundled
C99 loss with `cc`. Install `'.[native,learning]'` and add `--backend mujoco`
or `--backend torch` to replay on those backends.

## Import and fit

```sh
motion-id import examples/hip/lift.csv --rig examples/hip/rig.json -o local/lift.json
motion-id fit local/lift.json examples/hip/fit-*.json --budget 256 \
  --calibration examples/hip/calibration.json -o local/fit.json
motion-id export local/fit.json -o local/servo.json
motion-id replay local/servo.json examples/hip/validation.json
```

Each CSV is one run from rest. The four columns are `time_s,command_rad,enabled,position_rad`.
Enable is 0 or 1. Supply measured pendulum geometry in SI units and the
firmware P gain in the rig JSON. Alternatively pass one raw MD-300 hip
JSON log. The 5 ms grid holds only past commands. Interpolated positions
are labels for fitting and scoring. The executable model receives no
measurement corrections.

```python
from motion_id import Recording, fit, replay, score

r = Recording.load("examples/hip/fit-sine.json")
servo = fit([r], budget=128)
servo.export("one-run.json")
test = Recording.load("examples/hip/validation.json")
print(score(test, replay(servo, test))["mae_rad"])
```

## Public sources

The [recordings](https://github.com/mangdangroboticsclub/bam/releases/tag/md300-data-v1)
are from MangDang. The [BAM project](https://github.com/Rhoban/bam) describes
the controller and test stand. [Example selection](bench/example_data.py)
and [all split assignments](bench/split.json) identify the inputs. Run
`motion-id fetch data/md300_logs.zip` followed by
`motion-id prepare data/md300_logs.zip data` to recreate the full dataset.

Licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
