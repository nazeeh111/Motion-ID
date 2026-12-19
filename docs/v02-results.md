# MD-300 results · what to use

**Keep the mixed-schedule BAM M3 refit on side and knee.** It had lower
sweep endpoint error and closer overall interval coverage than the speed
curve chosen on validation. Replacing a few slow calibration runs with
faster excitation helped more than changing the actuator law. The hip
retains its profiled fit as a retrospective result.

[Per-run changes](../results/v02/paired-runs.csv) · [All ten methods](../results/v02/trajectories.csv) · [Calibration and runtime](v02-costs.md) · [Reproduce](v02-reproduction.md)

![Thirty of the 47 fresh sweep points lie below the diagonal. Coverage varies from 77.3% on knee gait to 99.7% on side abduction.](v02-pairs.png)

## What was decided when

The [split and metrics](https://github.com/nazeeh111/Motion-ID/commit/bfb0dad8415cf534ea2da3f7552eb3ede0d35b53)
came first. We fitted each output separately. On the validation sweeps
the speed curve beat matched M3 on mean absolute endpoint error, 23.20
versus 94.96 mrad on side and 34.70 versus 79.01 on knee. Each output
had **three** validation sweeps. The
[decision and executable sources](https://github.com/nazeeh111/Motion-ID/commit/8cf24222e9a3a530a004eea28a9a01302373a258)
and [independent digest pin](https://github.com/nazeeh111/Motion-ID/commit/70fb151ea7fcac413fc92844bc2db19fbc8165a2)
preceded test access. Validation counts are small, and the primary
fresh comparison **failed**.

| Measure | Original M3 schedule | Mixed M3, retained | Speed curve, pre-test choice |
| --- | ---: | ---: | ---: |
| Absolute endpoint, 47 sweeps | 71.58 | **57.27** | 64.44 |
| Signed endpoint, 47 sweeps | −59.96 | −26.57 | −35.21 |
| Last second MAE, 47 sweeps | 40.74 | **35.60** | 40.60 |
| Whole-run MAE, 47 sweeps | 16.71 | **15.28** | 16.64 |
| Coverage, 47 sweeps | 87.90% | 89.21% | 89.94% |
| MAE, all 169 fresh runs | 16.52 | **16.39** | 16.59 |
| Coverage, all 169 | 87.87% | **88.14%** | 84.11% |
| Gap from 90%, percentage points | 2.13 | **1.86** | 5.89 |
| Mean full width, all 169 | 62.33 | 61.62 | 52.65 |
| 90% interval score, all 169 | 180.43 | 178.56 | **129.33** |
| Missed ticks of 208,123 | 25,888 | 25,338 | 33,283 |

All angles are in milliradians. All means give each recording equal
weight. Endpoints use the final whole tick. The sign is predicted minus
measured. No measured angle enters after initialization. The hip results
are excluded above. These public recordings are fresh **to this project**.
They use one physical module per new output. There was no new acquisition.

The two right columns use identical fit and interval calibration
recordings. The original schedule has equal total recording time, with
four fewer fit sweeps and three fewer validation sweeps. All three
procedures have a 1,024-pass fitting budget. Version 0.1.0 originally
exposed only the hip importer. Its M3 estimation procedure was
[repeated from the old wheel](../bench/upgrade/reference.py) on the new
signals. It returned the same parameters and losses as the current M3
code on all six device/schedule combinations.

**The 20.0% sweep improvement is a schedule result.** The retained side
and knee model is precisely the same estimator as the matched M3 control.
There is no additional same-input accuracy claim for it. We retained
this control after observing both test regressions, without fitting new
parameters to the tests. In the [frozen summary](../results/v02/summary.json)
and raw numerical traces, **selected** always means the pre-test choice.
The [deployment record](../results/v02/deployment.json) gives the
subsequent release choices and their own measurements. Screened
comparisons on these runs need independent confirmation before reuse.

## Where the estimates change

Paired resampling draws complete load configurations within each output
5,000 times with replacement. The [original pairs](../results/v02/paired.json)
and the [deployment pairs](../results/v02/deployment.json) keep both
methods together. These ranges measure sensitivity to the sampled loads.
They cannot describe variation between devices.

| Change | Estimate | Central 95% of draws | Wins / losses |
| --- | ---: | ---: | ---: |
| Retained versus original, sweep endpoint | −14.31 | −49.44 to +12.61 | 30 / 17 |
| Retained versus original, last second MAE | −5.14 | −13.38 to −0.32 | 31 / 16 |
| Retained versus original, sweep MAE | −1.43 | −2.84 to −0.50 | 31 / 16 |
| Retained versus original, pooled coverage gap in pp | −0.27 | −0.66 to +0.82 | — |
| Speed curve versus matched, sweep endpoint | +7.18 | −3.25 to +22.80 | 21 / 26 |
| Speed curve versus matched, last second MAE | +5.00 | +2.54 to +8.34 | 9 / 38 |
| Speed curve versus matched, pooled coverage gap in pp | +4.03 | −0.30 to +6.16 | — |
| Speed curve versus matched, interval score | −49.24 | −94.48 to −18.51 | 141 / 28 |

Dropping any one output/load combination leaves the schedule endpoint
change between −22.27 and −1.12 mrad. Resampling can change its sign.
The observed pooled coverage gain is small. The mean **per-run** absolute
coverage gap actually rose from 12.00 to 12.13 pp with the new schedule.
Overcoverage on one load can offset a miss on another in the pooled mean.

### All controls

| Model | Fresh MAE | Sweep MAE | Sweep endpoint | Sweep last second | Fresh coverage | Width | Interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed M3 | 16.39 | 15.28 | 57.27 | 35.60 | 88.14% | 61.62 | 178.56 |
| Original M3 | 16.52 | 16.71 | 71.58 | 40.74 | 87.87% | 62.33 | 180.43 |
| Profiled | 16.59 | 16.64 | 64.44 | 40.60 | 84.11% | 52.65 | 129.33 |
| Profiled, fixed interval | 16.59 | 16.64 | 64.44 | 40.60 | 87.08% | 61.29 | 180.58 |
| Extended friction | 17.01 | 15.87 | 56.88 | 37.03 | 85.56% | 61.04 | 186.72 |
| Nominal MuJoCo | 27.43 | 19.23 | 109.03 | 51.02 | 92.73% | 163.12 | 330.63 |
| MuJoCo SysID | 21.54 | 23.75 | 86.97 | 51.47 | 92.61% | 121.93 | 235.32 |
| Causal history MLP | 29.37 | 31.26 | 130.60 | 80.67 | 95.84% | 262.58 | 333.38 |
| Published BAM M3, overlap | 14.97 | 15.01 | 40.46 | 30.82 | 83.54% | 45.97 | 148.31 |
| Published BAM M6, overlap | 15.08 | 15.44 | 43.65 | 32.77 | 81.90% | 44.80 | 152.43 |

The extended model edges out the mixed M3 endpoint mean by 0.39 mrad.
It loses on tail error, overall error, coverage gap and interval score,
and it failed validation qualification. Both published BAM controls
had access to overlapping data and unknown prior compute. They are
shown to expose that advantage and were excluded from selection.
The nominal plant had no parameter fit. All in-study controls received
the same separate interval calibration set.

### Uncertainty

The interval score is full width plus 20 times distance outside the
nearer edge. Lower is better. The adaptive model gives up overall
coverage in exchange for a much lower penalty, especially on large misses.
The fixed-width ablation holds its predicted centers unchanged.
[Equal-width diagnostics](../results/v02/equal-width.json) rescale
predicted widths using test inputs. At the 61.62 mrad width of mixed M3,
the adaptive model reaches 88.79% coverage and 123.23 mrad score. At
52.65 mrad, rescaled M3 reaches 84.87% and 180.00 mrad. These rescalings
are diagnostic only. No multiplier from this test is shipped.

### Per-output performance

The following table uses the **retained** model in each row. The gain
group contains the other gain-120 runs after assigning sweeps and wholly
unseen families. A gain-120 sweep appears only in the sweep row.

| Output and group | Runs | MAE | Absolute endpoint | Last second MAE | Coverage | Width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Side sweep | 24 | 17.30 | 60.83 | 38.68 | 92.66% | 79.22 |
| Side abduction, unseen | 31 | 9.37 | 9.39 | 11.82 | 99.69% | 79.22 |
| Side other gain 120 | 29 | 22.87 | 16.46 | 23.29 | 89.05% | 79.22 |
| Knee sweep | 23 | 13.18 | 53.55 | 32.38 | 85.61% | 44.24 |
| Knee gait, unseen | 30 | 20.27 | 35.61 | 26.86 | 77.27% | 44.24 |
| Knee other gain 120 | 32 | 15.32 | 13.05 | 16.31 | 84.74% | 44.24 |
| Hip sweep, retrospective | 25 | 11.65 | 27.47 | 21.96 | 94.70% | 63.00 |
| Hip gait, retrospective | 32 | 13.51 | 22.90 | 15.26 | 87.11% | 58.62 |
| Hip other gain 120, retrospective | 28 | 11.46 | 10.82 | 12.16 | 86.71% | 45.42 |

On all 85 retrospective hip runs, the profile records 12.29 mrad MAE
and 89.21% coverage. Matched M3 has slightly better MAE at 12.09 mrad
and lower coverage at 84.36%. The profile cuts retrospective sweep
endpoints from 40.12 to 27.47 mrad. All 168 original hip files had
already informed research in the previous version.

### Where to inspect failures

* The seven fresh sweeps with the two highest inertia ranks average
  **299.90 mrad** endpoint error and **71.44%** coverage. Across all
  47, median endpoint error is only 14.09 mrad. The mean is sensitive to
  these large errors.
* The worst endpoint is a knee sweep with 257.19 g at gain 120
  (600.78 mrad, source prefix **ab037198489174**). The biggest regression
  is a side sweep with 257.13 g at gain 120 (**0206d8019e2bd8**).
  It rises from 87.17 to 539.21 mrad.
* On the other gain-120 runs, side MAE rises from 20.65 to 22.87 mrad.
  The largest whole-run error is a 155.30 mrad nested sine on the
  side, source **1897684f734d52**. A 238.5 g knee gait at gain 80
  (**519ce7f04f0a81**) misses 1,074 ticks.
* A [sensitivity check](../results/v02/audit.json) disabling the speed
  curve while keeping its 960-pass base fit yields 56.93 mrad on fresh
  sweep endpoints. A 5 ms extra command delay changes predicted endpoints
  by 34.85 mrad on average. A 5% payload increase changes them by
  19.45 mrad. These sizes make a purely electrical interpretation unsafe.
  See [recording and mechanical assumptions](recordings.md).

Filter by the source prefix in the [paired table](../results/v02/paired-runs.csv)
or inspect the entire recording in the [offline viewer](https://github.com/nazeeh111/Motion-ID/releases/download/v0.2.0/compare.html).

### Horizon and implementation checks

Mean absolute error **at** a fixed time from the one shared start, in mrad.
These are individual horizons. Each run also has cumulative errors in the
[full table](../results/v02/trajectories.csv).

| All fresh | 5 ms | 100 ms | 500 ms | 1 s | 3 s | 5 s | Mean per-run RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original M3 | 0.95 | 3.64 | 8.07 | 6.33 | 18.57 | 21.54 | 24.23 |
| Mixed M3 | 0.94 | 3.61 | 8.04 | 6.17 | 18.20 | 21.86 | 23.70 |
| Profiled | 0.94 | 3.63 | 8.05 | 6.22 | 17.93 | 22.72 | 24.26 |

For all 254 recordings, [native MuJoCo versus PyTorch](../results/v02/deployment-parity.json)
covered 316,184 physical transitions. Maximum discrepancies on CPU
float64 were below 3.3 × 10⁻¹⁵ rad in angle, 3.7 × 10⁻¹⁴ rad/s in
velocity and 1.1 × 10⁻¹⁵ rad in interval half-width. The test includes
initialization, all ticks, JSON state exchange, two selective resets,
drive changes and four-tick holds. [Profile-only check](../results/v02/parity.json).

[Interventions](../results/v02/causality.json) replaced every post-initial
measurement in every recording. The 2,540 model/recording pairs all kept
the same predictions and intervals. Changing commands from tick 620
preserved every prediction and width through that tick and changed every
angle suffix. These are numerical checks on this workload. Physical
transfer, GPU parity and real-time hardware latency remain unverified.
