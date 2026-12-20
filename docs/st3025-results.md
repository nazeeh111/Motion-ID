# ST3025 · better sweeps, worse unseen motion

**Keep the fitted BAM M3 plant for general replay.** The challenger
reduced mean absolute sweep endpoint error by **23.0%** and reduced
the final-second error on all 16 sweeps. Its mean coverage was closer to
the 90% target. On the 57 primary recordings, however, its mean absolute
angle error (MAE) rose **16.7%**. The [registered limit](st3025-plan.md)
was 5%. These results concern one [Waveshare recording campaign](https://github.com/i1Cps/duck_mini_pro_headless/releases/tag/st3025-bam-data-v1).
They stand separately from the [MD-300 experiment](v02-results.md).

[![Endpoint error for every ST3025 sweep, ordered by load rank and gain, alongside the decision metrics](st3025-results.png)](../results/st3025/paired-runs.csv)

[Replay either model](st3025-reproduction.md) ·
[Watch the 15-second demonstration](https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/st3025-v0.2.0.mp4) ·
[Inspect individual trajectories](../results/st3025/trajectories.csv) ·
[Review the model card](st3025-method.md)

## The decision

All errors, widths and interval scores are in milliradians. Each complete
recording contributes equally. We start at the first measured pose at rest
and score all subsequent 5 ms ticks, with no later pose input, alignment
or reset. The endpoint is the magnitude of the signed final error.
The final second is the last 200 predictions from the same rollout.

| Criterion | Fitted M3 | Limited fit | Result |
| --- | ---: | ---: | --- |
| Absolute endpoint on 16 sweeps | 198.66 | **152.88** | Lower |
| Distance from mean coverage to 90% on 57 runs | 6.50 pp | **6.00 pp** | Smaller |
| Interval score on 57 runs | 187.91 | **123.02** | Lower |
| MAE on 57 runs | **20.23** | 23.60 | **Failed** the 21.24 ceiling |
| Final-second MAE on 16 sweeps | 78.30 | **51.05** | Below the 82.21 ceiling |
| Median paired CPU time per training sample | 1.000× | 1.011× | Below the 1.05× ceiling |

The [plan](https://github.com/nazeeh111/Motion-ID/commit/9623d75d1b7658a99ccc6e35651314ac10dd14e5)
fixed the split before inspecting servo responses. On nine validation
runs the challenger lowered MAE from 22.00 to 21.34 mrad and improved
coverage from 95.81% to 89.87%. The [choice and weights](https://github.com/nazeeh111/Motion-ID/commit/30a219edec6d601c8193129eb38c11625eac1cc6)
and [verification manifest](https://github.com/nazeeh111/Motion-ID/commit/4897a2acb08f7d378dcdc1c1c899f7a8b671ad78)
were public before testing. The first import stopped before scoring on
identical, stationary passive signals. The [published import correction](https://github.com/nazeeh111/Motion-ID/commit/f4f0b6ab77b32be0382b2b0f48e29615d60bac79)
retains all passive files separately. All 108 non-passive signals are
distinct. No test recording changed the fit or the interval.

## Where accuracy changed

| Test group | Runs | M3 MAE | Limited MAE | M3 coverage | Limited coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frequency sweeps | 16 | 27.10 | **23.17** | 92.40% | 89.27% |
| Nested sinusoids, absent in development | 27 | **15.33** | 23.32 | 99.22% | 79.74% |
| Other unseen gain-8 motions | 14 | **21.82** | 24.61 | 95.92% | 86.21% |
| All primary runs | 57 | **20.23** | 23.60 | 96.50% | 84.00% |
| Passive diagnostic only | 27 | 1.32 | 1.10 | 100% | 100% |

Sweeps at gain 8 belong to the sweep stratum. Nested sinusoids at gain 8
belong to the unfamiliar family. Neither is counted twice. At gain 16
the three sweep endpoints worsened from 78.26 to 107.45 mrad, although
the final-second MAE fell. The gain-32 endpoints went from 149.35 to
46.16 mrad across three sweeps. Inspect the [pairs](../results/st3025/paired-runs.csv)
before applying these averages to another load.

The history MLP, nominal plant and MuJoCo SysID are additional references.
All start from the same observations and use no pretrained parameters.
The columns below are **cumulative MAE** from initialization through
20, 200 and 1,000 ticks, followed by the full-run result. The CSV also
includes exact-horizon errors, RMSE, signed drift and missed ticks.

| Method on 57 runs | 100 ms | 1 s | 5 s | Full MAE | Coverage | Width | Interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal MuJoCo | 6.82 | 24.70 | 96.55 | 115.33 | 97.25% | 1248.48 | 1494.08 |
| MuJoCo SysID | 5.78 | 14.44 | 20.70 | 26.60 | 97.11% | 224.03 | 277.16 |
| History MLP | 5.20 | 17.24 | 55.38 | 68.45 | 97.77% | 864.52 | 924.79 |
| Fitted M3 | **5.12** | **12.20** | **16.80** | **20.23** | 96.50% | 159.37 | 187.91 |
| M3 with extra weight on fast runs | 6.43 | 17.19 | 20.79 | 23.00 | 96.63% | 155.59 | 173.53 |
| Limited fit | 6.22 | 16.96 | 21.45 | 23.60 | 84.00% | 82.81 | **123.02** |

## How reliable is the apparent coverage gain?

The aggregate gap fell by only **0.50 percentage points**. The new
intervals were much narrower and missed too often. The **mean of the
individual absolute coverage gaps** rose from 7.60 to 10.15 points, and
from 3.42 to 5.57 on sweeps alone. The two measures answer different
questions because overcoverage can cancel undercoverage in the aggregate.
Among active test recordings, powered and drive-off coverage was
97.09% and 89.78% for M3, versus 83.99% and 84.21% for the challenger.
See the [mode weighting and calibration observations](st3025-method.md#empirical-90-bands).

At the same mean width as the challenger, simply scaling the M3
intervals would give 86.60% coverage and an interval score of 166.57.
Scaling the challenger to the M3 width would give 99.12% and 162.40.
These are retrospective width diagnostics. Neither multiplier is
deployed. Interval score is full width plus 20 times the distance
outside the band. Lower scores reward narrow intervals while penalizing
large misses.

We resampled the seven load configurations together with all their runs
5,000 times, keeping model pairs intact. The central 95% ranges below
describe sensitivity to those loads. They cannot estimate manufacturing
variation from one campaign. Differences are **limited minus M3**.

| Difference | Estimate | Resampling range | Range after omitting one load |
| --- | ---: | ---: | ---: |
| Sweep endpoint, mrad | −45.79 | −108.38 to +0.97 | −56.41 to −15.69 |
| Sweep last-second MAE, mrad | −27.25 | −31.40 to −23.77 | −28.57 to −25.30 |
| Primary coverage gap, pp | −0.50 | −2.34 to +1.60 | −1.15 to +0.07 |
| Primary MAE, mrad | +3.37 | +2.55 to +4.12 | +3.14 to +3.74 |
| Primary interval score, mrad | −64.89 | −85.11 to −39.33 | −74.55 to −59.24 |

The sweep endpoint and primary coverage-gap ranges include zero.
The final-second improvement and the all-run MAE regression are more
consistent. See [full results, sensitivity ranges and checks](../results/st3025/summary.json).

## What could look like a torque limit?

The limited model changes the training loss as well as the torque law.
Reweighting M3 alone reduced the sweep endpoint from 198.66 to 163.92
mrad. The fitted 4.19 N m cap activated on just **96 of 19,170 sweep ticks**
in five recordings. It never activated on the 41 other primary runs.
Removing the cap while keeping the other fitted parameters increased
the endpoint to 172.56 mrad. Neither comparison alone identifies a
physical current limit.

[Post-test perturbations](../results/st3025/sensitivity.json) quantify
several alternatives. Each column below changes one assumption from the
limited fit, keeps the other parameters fixed and rolls forward again
from the beginning. Shift both the initial reading and scoring labels
for the encoder check, while keeping commands fixed.

| Assumption | Smaller value | As fitted | Larger value |
| --- | ---: | ---: | ---: |
| Delay ±5 ms, sweep endpoint | 189.45 | 152.88 | 118.96 |
| Arm length ±2%, sweep endpoint | 163.28 | 152.88 | 144.36 |
| Encoder zero ±1 count, sweep endpoint | 151.53 | 152.88 | 154.22 |
| Delay ±5 ms, unfamiliar-family MAE | 19.27 | 23.32 | 28.11 |

A single tick of timing error can account for much of the apparent
improvement on these sweeps while moving unfamiliar-family errors in
the opposite direction. These perturbations illustrate sensitivity.
They are neither estimates of real metrology errors nor corrections
to a released model. Measure the goal-write time, supply, current,
external link angle and actual lever arm in [physical replication](physical-trials.md).

## Matched calibration and policy training

The two primary fits use identical 29-run signals (173.780 s) and
13 calibration signals (77.900 s). Validation uses nine separate
signals (53.925 s). Duration excludes setup, settling and communications
before the first logged sample. Only one CPU thread is allowed. A
complete new calibration has ceilings of 1,024 fit passes plus one
interval pass, 180 CPU seconds and 2 GiB RSS. The limited model spends
one of its 1,024 passes on residual features. These are matched
**limits**, with actual expenditures below. Research and method search,
independent checks, downloading and test inference are outside calibration.
No turnkey prior BAM fits are used.

| Calibration | Fit passes | Process CPU s | Elapsed s | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| [M3](../results/st3025/fit-bam-m3.json) | 1,024 | 2.534 | 79.85 | 43.0 |
| [Weighted M3](../results/st3025/fit-weighted-m3.json) | 1,024 | 2.631 | 91.02 | 42.3 |
| [Limited](../results/st3025/fit-limited.json) | 1,024 | 2.733 | 100.65 | 42.3 |
| [Nominal](../results/st3025/fit-nominal.json) | 0 | 0.142 | 3.32 | 59.2 |
| [SysID](../results/st3025/fit-sysid.json) | 312 | 51.408 | 1424.16 | 73.0 |
| [History MLP](../results/st3025/fit-learned.json) | 160 epochs + 1 score | 17.362 | 335.12 | 207.2 |

Child compiler time adds 0.255 CPU seconds to M3 and 0.421 to limited.
The worker had substantial scheduling delays. Wall times and CPU times
are both disclosed. An optimizer iteration and a network epoch require
different work. SysID exhausted its improvement tolerance on iteration 19.

Actual single-thread PyTorch actor-critic training used 128 environments,
four 5 ms ticks per decision and four optimizer updates per block.
The [paired timing run](../results/st3025/training.json) used two warmups
and 24 counterbalanced blocks of 20,480 decisions per method. Initial
weights and random draws were matched. The same-dynamics point control
checks the interval overhead. Each arm took 96 measured updates and
491,520 decisions. Separate five-block runs measure process peak RSS.
Rates are medians across blocks. The median paired ratio can differ
from the ratio of two median rates.

| Training plant | Decisions / CPU s | Decisions / elapsed s | Isolated peak MiB |
| --- | ---: | ---: | ---: |
| [M3](../results/st3025/training-bam-m3.json) | 218,531 | 10,483 | 186.0 |
| [Weighted M3](../results/st3025/training-weighted-m3.json) | 218,975 | 10,489 | 182.8 |
| [Limited](../results/st3025/training-limited.json) | 210,455 | 10,744 | 213.5 |
| Limited without interval | 226,090 | 11,210 | — |

The paired CPU ratio of limited to M3 was 1.0111, with middle half
0.941–1.113. Ten of 24 blocks exceeded 1.05. The paired wall-time ratio
was 1.0194. The limited fit passed the median criterion and used more
peak memory. No GPU or hardware policy-transfer result is claimed.

## Execution checks

The [backend test](../results/st3025/parity.json) covers both primary
models and every one of the 100,670 post-initial ticks per model in
84 test recordings. The largest differences from native MuJoCo were
1.17 × 10⁻¹⁵ rad in position, 1.25 × 10⁻¹⁴ rad/s in velocity and
6.94 × 10⁻¹⁷ rad in radius. It also checks command history, enable,
initialization, JSON round trips, cross-backend handoff, selective reset
and held control actions. Reset tests are separate from accuracy runs.

The C99 trajectory kernel agreed with scalar replay and the upstream
BAM M3 simulator agreed within 1.12 × 10⁻¹⁵ rad. For every method and
recording we replaced the observations after initialization. No forecast
or band changed. Altering commands and drive from tick 620 changed
every suffix and left samples up through tick 620 unchanged.
