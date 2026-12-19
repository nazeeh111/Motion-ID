# MD-300 hip benchmark · v0.1.0

> This page covers the previous hip study in [v0.1.0](https://github.com/nazeeh111/Motion-ID/tree/v0.1.0). See the [v0.2 results](v02-results.md) for all three outputs.

**The release uses a refitted BAM M3 model.** The extended variant fit its
training data slightly better, then lost on validation. We [froze the choice
on GitHub](https://github.com/nazeeh111/Motion-ID/commit/2073f53558242c5ad16cfe67f40d24768a40cb25)
before scoring the test set. The gain in Motion ID is an executable, faster
implementation of those selected dynamics, with no extra observations.

## What happens after one initialization

These are physical recordings from the [MD-300 rig](recordings.md).
The simulator sees the first angle, fixed rig and controller settings, and
the sequence of position goals and enable bits. It gets no further angles,
measured velocities, currents or periodic state corrections. All 116,433
post-initial ticks across 92 complete test runs are scored. Each trajectory
has equal weight. Each number below is mean absolute angular error in
milliradians. Lower is better.

| Method | Validation (9) | New gain (28) | Sweep (32) | Gait (32) | All tests (92) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal MuJoCo | 37.35 | 29.38 | **14.24** | 23.28 | 21.99 |
| MuJoCo SysID | 30.43 | 18.57 | 20.75 | 17.50 | 18.96 |
| **BAM M3 refit** | **14.29** | **11.50** | 14.69 | **15.72** | **14.08** |
| Extended model | 15.07 | 12.18 | 20.01 | 20.36 | 17.75 |
| History MLP | 32.60 | 17.19 | 58.43 | 42.83 | 40.45 |

M3 reduced the mean error by **36.0% versus nominal** and **25.7% versus
SysID** under the common ceilings. It beat nominal on 58 of 92 recordings
and lost on 34. The paired mean difference was −7.92 mrad. Resampling eight
module and load cells gave a descriptive 2.5th–97.5th percentile range of
−14.33 to −2.02 mrad. Cells share just two physical modules. This is not a
population confidence interval. On just the two unfamiliar motion families,
the mean was 15.21 mrad versus 18.76 nominal.

[Individual runs](../results/trajectories.csv) ·
[Validation decision](../results/selection.json) ·
[Aggregates and paired differences](../results/summary.json)

### Published priors

[BAM](https://github.com/Rhoban/bam/tree/a3d02daa3d97c0af5736bc9f47b3209537db7141/bam/mangdang)
also supplies already-fitted parameters. Its M3 and M6 models achieved
13.29 and 13.47 mrad respectively on our 92-run set. The upstream identification
used the same source collection, including examples from both motion
families we withhold, with gain 120 reserved for validation. Those lower
errors do not represent unseen-family performance at a matched calibration
budget. We keep them in the output as overlap diagnostics. No distributed
BAM weights initialize the matched fits. BAM itself scores the M3 refit
with controller simulation enabled and periodic reset disabled.

## Where the released model misses

The horizon columns show absolute error at that elapsed tick, measured
from the only initialization. They are not short-window predictions.
RMSE is the mean of the trajectory RMSEs. End is the mean absolute error
at the last tick, which is also absolute drift from the matched initial angle.
Angular metrics use mrad. Coverage is the mean fraction of a run inside
its calibrated band.

| Method | 100 ms | 1 s | 5 s | End | RMSE | Band half-width | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | 3.96 | 12.90 | 19.37 | **35.85** | 31.24 | 64.99 | 91.9% |
| SysID | 3.27 | 8.21 | 24.01 | 39.40 | 26.77 | 61.03 | 94.0% |
| M3 refit | **2.51** | 5.42 | **14.86** | 36.37 | **20.37** | 22.82 | 81.3% |
| Extended | 2.53 | **5.38** | 17.59 | 63.19 | 28.03 | 23.26 | 76.7% |
| History MLP | 5.90 | 8.34 | 53.42 | 58.73 | 60.26 | 99.94 | 86.5% |

* **Late sweep drift.** M3's sweep endpoint error was 71.11 mrad versus
  39.69 nominal. Its overall signed endpoint bias was +9.48 mrad and its
  worst whole-run MAE was 44.57 mrad. A mean reduction does not justify
  preferring it for every motion.
* **Undercoverage.** The target was 90% on calibration residuals. Test
  coverage reached 85.8% at the new gain, 82.6% on sweeps and 76.1% on
  gait. A narrow band can be wrong. Do not treat it as a safety bound.
  The band was not retuned on the test data. [Calibration output](../results/uncertainty.json)

## Calibration effort

Each eligible fit had the same 48 trajectories (287.035 s), one CPU
thread, at most 1,024 full passes, 180 process CPU seconds and 2 GiB
peak process RSS. Add 53.815 s for validation and 113.630 s for interval
calibration, for 454.480 s of distinct development recordings. The original
investigator's setup, collection downtime and upstream engineering hours
are unknown. These are observed signal durations and local compute costs.

| Fit | Full passes | CPU s | Elapsed s | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| [M3](../results/fit-bam-m3.json) | 1,024 | 3.47 | 60.45 | 41.95 |
| [Extended](../results/fit-motion.json) | 1,024 | 3.20 | 57.56 | 42.14 |
| [SysID](../results/fit-sysid.json) | 184 | 40.45 | 848.11 | 124.09 |
| [MLP](../results/fit-learned.json) | 160 | 18.96 | 290.10 | 258.19 |

A pass has different computational cost for different estimators. Nominal
uses zero fit data and zero search. The machine was shared and wall time
varied markedly. Processes could overlap. The [protocol](protocol.md)
defines timer scopes and how we counted prior information.

A post-selection [nested data study](../results/effort.json) used the
same 1,024-candidate budget, the same seed and a fixed permutation of
whole fit runs. With 8, 16, 32 and 48 runs the M3 errors were 17.90,
15.17, 14.85 and 14.08 mrad. One subset ordering cannot establish a
universal sample requirement. These curves did not select the release.

## Training speed at fixed model and calibration

The [paired experiment](../results/paired.json) trains separate copies
of the same stochastic actor and critic using the exact same calibration,
model parameters, resets, references and noise. Each path executed
245,760 measured policy samples. We rotated the order through all six
permutations twice. Each action covers four 5 ms physics ticks.

| Implementation of M3 | Median samples per wall s | Median samples per CPU s |
| --- | ---: | ---: |
| Upstream BAM, vectorized NumPy | 6,588 | 168,048 |
| Motion ID, eager PyTorch | 9,162 | 181,589 |
| Motion ID, fused CPU action hold | **10,656** | **242,367** |

Median **within-block** elapsed-time speedup was **1.54× versus BAM**
(interquartile range 1.16–1.83, 12 of 12 blocks faster) and **1.26×
versus eager PyTorch** (1.03–1.48, 9 of 12). The corresponding CPU-time
ratios were 1.43× and 1.34×. Ratios are paired before taking the median.
Maximum differences in policy weights and update traces were 1.12 × 10⁻¹⁶
and 5.56 × 10⁻¹⁶ or less. This is a CPU implementation result under this
workload. It says nothing about a CUDA rollout or hardware transfer.

### Isolated process runs

A separate fresh-process experiment measures peak resident memory. It includes
interpreter and library memory. Each row represents 102,400 measured policy
samples over 20 Adam updates after two warmups, with 128 environments.
Intervals include action sampling, physics, returns, backpropagation and
optimizer work. CLI startup and model construction are excluded from the
timed blocks. The host was macOS arm64, CPython 3.12.16, PyTorch 2.15.0
and MuJoCo 4.0.1. No GPU was used.

| Implementation | Samples/s | Physics ticks/s | Peak RSS MiB |
| --- | ---: | ---: | ---: |
| [Nominal, native loop](../results/policy-nominal.json) | 1,726 | 6,905 | 279.2 |
| [SysID, native loop](../results/policy-sysid.json) | 1,715 | 6,860 | 267.3 |
| [Upstream M3](../results/policy-bam-upstream.json) | 9,373 | 37,492 | 243.8 |
| [M3, PyTorch](../results/policy-bam-m3.json) | 8,140 | 32,560 | 226.8 |
| [M3, fused](../results/policy-bam-fused.json) | 9,177 | 36,708 | 211.0 |
| [Extended, PyTorch](../results/policy-motion.json) | 10,815 | 43,260 | 245.5 |
| [Extended, fused](../results/policy-motion-fused.json) | 17,355 | 69,418 | 198.9 |
| [History MLP](../results/policy-learned.json) | 5,879 | 23,517 | 291.6 |

Here the upstream M3 wall rate slightly exceeded the fused rate. The runs
were made at different times. Use the interleaved comparison above to
evaluate speed under shared scheduling. Native rows include a Python
per-environment driver. The measurements include driver overhead. They apply to these
implementations. The MLP uses float32 dynamics, the physical simulations use
float64, and all use a float64 policy.

## Confounding checks

[Fixed perturbations](../results/sensitivity.json) change one assumption at
a time. Holding each goal one extra tick raised MAE from 14.08 to 21.06
mrad. A +0.5° encoder bias applied to the starting reading and scoring labels
raised it to 16.81. Increasing payload mass and payload inertia together by
5% gave 15.76. Adding 2 mm to nonempty arm lengths gave 14.71. These hypothetical
perturbations quantify sensitivity. Diagnosing a hardware fault would require
independent measurements.

Thirty-two test runs had nonzero first reported speed. Initializing velocity
from this reading changed the first 100 ms MAE from 2.03 to 3.06 mrad
and whole-run MAE to 14.11 mrad. All primary comparisons retain the
predeclared zero initial velocity. [Physical follow-up](physical-trials.md)
describes independent measurements needed to separate the alternatives.

## Numerical agreement

[Native parity checks](../results/parity.json) compared the same calibrated
JSON model in MuJoCo, PyTorch and the optional CPU kernel. On every
post-initial test tick the largest float64 CPU discrepancy was
1.95 × 10⁻¹⁵ rad in position and 3.78 × 10⁻¹⁴ rad/s in velocity or less.
A separate check reset environments 1 and 3 in a batch of five, transferred
state as JSON across implementations and compared 400 further steps.
The other three rows retained their states and clocks.

[Policy-path checks](../results/policy-parity.json) also compare the upstream
BAM simulator and the fused path on held actions. The regular path and the
CPU kernel agree through one- and four-tick commands. Hardware mismatch is
orders of magnitude larger than these numerical differences.
