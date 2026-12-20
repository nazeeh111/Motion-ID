# Calibration and training costs

The registered reference uses the **0.1.0 implementation**, with
its M3 estimator fitted to the same recordings as the new model. Both
versions were timed on the same shared arm64 macOS host. The CPU quota
varied considerably. Report actual elapsed throughput as well as CPU cost.
These numbers are specific to this machine and workload.

[Design](v02-protocol.md) · [Equations and training workload](v02-method.md) · [Rerun](v02-reproduction.md)

## Recording effort

All values below are full 5 ms grid intervals. The count includes the
time that validation consumes. There are no discarded warm-up windows.
One historical acquisition serves one partition within a given experiment.

| Output | Fit | Validation | Band calibration | Total |
| --- | ---: | ---: | ---: | ---: |
| Side | 45 runs, 269.080 s | 9 runs, 53.820 s | 18 runs, 107.640 s | 72 runs, 430.540 s |
| Knee | 41 runs, 245.180 s | 8 runs, 47.845 s | 17 runs, 101.660 s | 66 runs, 394.685 s |
| Hip, retrospective | 48 runs, 287.035 s | 9 runs, 53.815 s | 19 runs, 113.630 s | 76 runs, 454.480 s |

The matched M3 and profiled fits have identical signal digests, also
shared with the extended, SysID and learned controls. Nominal dynamics
require only the separate interval calibration. For the schedule control,
seven reversals replace seven sweeps and total recording time stays equal
on every output. On the knee, one 5 ms interval moves between fit and
validation. No additional trajectory is collected. The validation
comparison for every candidate uses the common mixed validation set.
The old-schedule fit has no access to its validation recordings or to
any fresh test sweep. This estimates the contribution of changing the fit
schedule. It is not a repeat of an earlier side or knee validation result.

The archive does not measure technician setup, mounting, waiting, thermal
conditioning or failure recovery. These are signal durations. They cannot
establish the time a lab would need to calibrate another device.

## Estimation

One CPU thread, at most 180 process CPU seconds, 1,024 evaluation passes
and 2 GiB peak process RSS per candidate. The matched search uses 1,024
full passes. The profiled fit charges 960 base passes, 63 probe passes
and one full residual pass. Both procedures then use the same calibration
signals once. The raw measurements include the interval calculation.
Elapsed times are given to make the scheduling effects visible.

| Output and estimator | CPU s | Elapsed s | Peak RSS MiB | Compiler child CPU s |
| --- | ---: | ---: | ---: | ---: |
| [Side M3](../results/v02/fit-side-matched.json) | 3.218 | 102.35 | 88.75 | 0.199 |
| [Side profiled](../results/v02/fit-side-profiled.json) | 3.181 | 90.50 | 90.19 | 0.235 |
| [Knee M3](../results/v02/fit-knee-matched.json) | 3.072 | 120.54 | 88.48 | 0.339 |
| [Knee profiled](../results/v02/fit-knee-profiled.json) | 2.838 | 72.88 | 92.20 | 0.205 |
| [Hip M3](../results/v02/fit-hip-matched.json) | 3.453 | 117.59 | 89.92 | 0.359 |
| [Hip profiled](../results/v02/fit-hip-profiled.json) | 3.343 | 91.70 | 92.06 | 0.226 |

Compiler time is measured separately from the process CPU cap. It is
included in elapsed time. The single fit timings are too noisy for a
claim of faster calibration. All fits satisfy the registered limits.

The other controls consumed the following process CPU seconds per
output. The MLP trained from scratch for 160 epochs. Its timing includes
one additional forward pass over the fit set for scoring, bringing the
total to 161 fit traversals before interval calibration. One epoch and
one candidate simulation have different costs. SysID counted each
residual vector evaluated by MuJoCo's optimizer. It took 184, 282 and
295 calls respectively. The extended dynamics and the original-schedule
M3 used the full 1,024 passes. The largest supplemental peak was 218.1 MiB.

| Estimator | Side | Knee | Hip |
| --- | ---: | ---: | ---: |
| [Original-schedule M3](../results/v02/fit-side-legacy.json) | 3.201 | 2.901 | 3.476 |
| [Nominal with calibration](../results/v02/cal-side-nominal.json) | 0.132 | 0.119 | 0.128 |
| [MuJoCo SysID](../results/v02/cal-side-sysid.json) | 39.482 | 52.889 | 66.838 |
| [History MLP](../results/v02/cal-side-learned.json) | 24.052 | 22.322 | 22.163 |
| [Extended friction](../results/v02/cal-side-motion.json) | 3.143 | 2.868 | 3.387 |

Each supplemental **cal** report ties the fit to the calibration run
and adds both costs. See [all raw reports](../results/v02). External BAM
weights used earlier training on overlapping input. Their training cost
is unknown. They are excluded from this resource comparison and selection.
The profiled model uses design knowledge from the previous hip study.
These are per-device refit budgets, excluding development, verification
and model-selection sweeps over validation.

## Actual policy training

The shipped side and knee use the optimized M3 kernel. Hip uses the
profiled kernel. All three are below the registered CPU ratio ceiling
of 1.05 versus the 0.1 implementation. The isolated M3 memory checks
were added after retention. The timed M3 arm was already in every paired
block. M3 on both schedules uses the same stepping algorithm. For the
runtime comparison all arms follow the same mixed input workload.

| Shipped output | Samples/s | CPU time ratio | Elapsed time ratio | Process peak MiB |
| --- | ---: | ---: | ---: | ---: |
| [Side M3](../results/v02/training-side-matched.json) | 5,839 | 0.814 | 0.793 | 195.4 |
| [Knee M3](../results/v02/training-knee-matched.json) | 6,480 | 0.755 | 0.838 | 203.6 |
| [Hip profile](../results/v02/training-hip-profiled.json) | 7,903 | 0.836 | 0.836 | 173.1 |

[Deployment calculations](../results/v02/deployment.json) come from the
same 24 paired blocks detailed below. On this host, resident memory was
higher for the shipped models than for the old implementation.

### Frozen speed-curve experiment

One sample here is one 20 ms policy decision, or four 5 ms physics ticks.
Each of the four arms performs 96 measured optimizer updates per output.
Each arm therefore accounts for 491,520 timed samples and 1,966,080
physics transitions per output. The comparison includes episode resets,
rollout, feedback, returns, backpropagation and optimizer work. The median
elapsed sample rates below come from the paired runs. Peak RSS comes
from separate processes, each with 102,400 timed samples. RSS is total
resident memory, including the runtime and libraries.

| Output | 0.1 samples/s | Profile samples/s | 0.1 peak MiB | Profile peak MiB |
| --- | ---: | ---: | ---: | ---: |
| [Side](../results/v02/training-side.json) | 4,959 | 6,065 | [167.2](../results/v02/training-side-v01.json) | [169.0](../results/v02/training-side-profiled.json) |
| [Knee](../results/v02/training-knee.json) | 5,225 | 6,593 | [187.5](../results/v02/training-knee-v01.json) | [173.6](../results/v02/training-knee-profiled.json) |
| [Hip](../results/v02/training-hip.json) | 6,357 | 7,903 | [166.7](../results/v02/training-hip-v01.json) | [173.1](../results/v02/training-hip-profiled.json) |

**Time ratios below one favor the profiled model.** Each ratio uses the median
of the 24 within-block comparisons. Brackets give the middle 50% of
the blocks. The 1.05 ceiling applies to the first numeric column.

| Output | CPU / 0.1 [IQR] | Elapsed / 0.1 [IQR] | CPU / optimized M3 | CPU / same plant without intervals |
| --- | ---: | ---: | ---: | ---: |
| Side | 0.807 [0.719, 0.912] | 0.781 [0.507, 1.095] | 0.999 | 1.064 |
| Knee | 0.786 [0.660, 0.848] | 0.729 [0.612, 0.926] | 1.005 | 1.034 |
| Hip | 0.836 [0.766, 0.890] | 0.836 [0.676, 1.104] | 1.081 | 1.034 |

The old plant also benefits from the direct CPU buffer path. This matters
when interpreting the result. On the two fresh outputs the profiled
model takes within 1% of the optimized M3 CPU time. On the retrospective
hip it takes **8.1% more**. Updating and emitting uncertainty costs 3.4–6.4%
versus the same plant without it. In both same-plant checks, the maximum
difference in losses, rewards and updated actor weights was zero. No
GPU throughput, real-time latency bound or policy-transfer claim follows.

The initial 12-block implementation narrowly failed the hip gate. Its
[side](../results/v02/pilot-training-side.json), [knee](../results/v02/pilot-training-knee.json)
and [hip](../results/v02/pilot-training-hip.json) measurements remain
available. The revision and the reason for remeasurement are documented
in [the method](v02-method.md#runtime-experiment).
