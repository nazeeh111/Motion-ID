# Motion ID 0.2 · evaluation plan

The two questions are whether the actuator can finish a frequency sweep
closer to the observed angle and whether its 90% prediction interval is
better calibrated. The unit of analysis is one complete recording. The
earlier [hip study](results.md) is development evidence for this release.

## What is fresh

The pin is the [MD-300-150 raw release](https://github.com/mangdangroboticsclub/bam/releases/tag/md300-data-v1).
v0.1.0 used all 168 hip files. The 163 side and 158 knee recordings are
new to Motion ID. These are separate gear trains in the same kind of module,
with one recorded physical module per new output. Fit them independently.
Use only acquisition metadata, raw digests and timestamps to define the
[split](../bench/upgrade/plan.json). The file headers and clock spacings
were inspected before the split. The old hip errors informed this design.

* Use the [original rule](protocol.md) for splitting lifts, reversals and
  nested sinusoids. Use four increasing-frequency sinusoids in place of
  four reversals for fitting. Replace three validation reversals with three
  other sinusoids. The replacements match total recorded grid time exactly.
* The four fit sweeps use gain 80 and inertia ranks 2, 5, 6 and 7 out of
  0–7. The validation sweeps use ranks 4 and 6 at gain 40 and rank 5
  at gain 160. Resolve equal inertia by module, arm length and payload.
  [The assignment code](../bench/upgrade/design.py) lists every swap.
* Hold out all remaining frequency sweeps, every gain-120 recording and
  the entire output-specific family, including all abduction sweeps on
  the side and all gait trajectories on the knee. The three reporting
  groups are disjoint in this order of priority. Repeats stay together.
* The seven displaced reversals per output are reserved for the original
  acquisition control. No such recording contributes a test score.

| Output | Fit | Validation | Band calibration | Sweep test | Family test | Gain test | Legacy only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Side, bus 7 | 45 | 9 | 18 | 24 | 31 | 29 | 7 |
| Hip, bus 8, retrospective | 48 | 9 | 19 | 25 | 32 | 28 | 7 |
| Knee, bus 9 | 41 | 8 | 17 | 23 | 30 | 32 | 7 |

The primary comparison has 47 fresh frequency sweeps and 169 fresh test
runs in total. The abduction sweep is a different, fully unseen waveform.
Report it separately. Treat all hip results as retrospective, including
the 25 chirps unused by the new fitting and validation procedure.

## Control the comparison

Compare the release candidate against the **v0.1.0 BAM M3 fitting
algorithm on exactly the same new inputs**. Also run M3 on the original
acquisition plan, scoring the same test set. This separates the effects
of excitation and estimator. The previous program only imported hip data.
The same per-axis import is shared by all new comparisons. Do not copy
fitted coefficients across outputs or use the distributed BAM weights.

Keep the 5 ms step, input timing, stationary initial velocity, measured
initial angle and zero-order hold from [the recording card](recordings.md).
All predictions run open loop. A score uses every post-initial tick.
No intermediate reset, measured speed, post-initial position, temperature
or measured effort can enter a prediction or its interval. The model gets
the rig, fixed firmware setup, command and drive bit. Never use a filename,
motion family, elapsed fraction of the recording or final time to vary
an online prediction.

Keep the per-candidate ceilings of 1,024 complete fit evaluations, one CPU
thread, 180 process CPU seconds and 2 GiB peak process RSS. Count reduced
evaluations conservatively as full evaluations. Record actual costs,
including any extra calibration passes separately. Freeze the deployable
model and uncertainty procedure before scoring fresh test labels. Compare
on validation and retain the previous dynamics when the alternative lacks
support. Report development work separately from per-device calibration.

Match the CPU training workload in both arms. Use 128 environments, one
policy step per four physics ticks, the same starting weights, policy,
random streams, reference schedule, horizon, updates and batch size.
Counterbalance execution order and report both elapsed and CPU ratios.
Use a 5% non-inferiority margin on the median paired CPU time per policy
sample, the same 2 GiB RSS ceiling and equal thread counts. Report the
interval cost explicitly as well as dynamics alone. Include reset,
learning, gradient and optimizer work. Keep raw blocks for inspection.
Measure separate processes for resident memory. No GPU or physical
transfer inference follows.

## Score before drawing conclusions

1. Primary drift metric is the mean absolute final angle error on the
   47 fresh frequency sweeps. Also report signed drift, mean absolute
   error over the last second, whole-run MAE and individual paired changes.
2. Primary uncertainty metric is distance from 90% coverage in percentage
   points on all 169 fresh runs. Give each recording equal weight. Report
   widths, missed samples and the 90% interval score in radians. The score
   adds width to 20 times the distance outside the nearer boundary for a
   miss. Lower is better. A coverage change with worse interval score
   alone is insufficient evidence for a better uncertainty model.
3. Disclose each output and family separately. Include worst cases,
   short and long horizons and an equal-mean-width diagnostic. Label any
   width adjustment using test predictions as a diagnostic. Never deploy
   that adjustment. A 90% marginal target is no safety or pathwise guarantee.
4. Give paired resampling ranges by output and load cell. These describe
   sensitivity to the measured loads. They cannot quantify uncertainty
   across unobserved modules. Report regressions alongside gains.

The training objective, uncertainty estimator, validation decision, model
hashes and code revision will be fixed before the first test pass. Any
subsequent correction must identify the defect and its effect. Never use a
test outcome to tune a candidate and call the rerun fresh.
