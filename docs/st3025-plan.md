# A second test on an independent actuator

The MD-300 speed curve failed the two primary targets. The matched M3
baseline finished the 47 sweeps closer to the observations, by 7.18 mrad
on average. Across 169 fresh runs it also had the smaller 90% coverage
gap. Preserve those comparisons and keep M3 with the mixed recording
schedule for side and knee deployment. Investigate the remaining problem
on separate, previously unused data. No ST3025 result can reverse the
MD-300 verdict. Report the two studies separately.

## Sources and split

Use the [Waveshare ST3025 raw release](https://github.com/i1Cps/duck_mini_pro_headless/releases/tag/st3025-bam-data-v1)
linked from [BAM](https://github.com/Rhoban/bam/blob/a3d02daa3d97c0af5736bc9f47b3209537db7141/docs/usage/actuators.rst).
Before fixing this partition, inspect only filenames, header fields,
channel names, clocks, the archive readme and upstream implementation.
No motion responses or published fitted weights inform the split.
The actuator differs in firmware, gain range, geometry and loads.

* Order the seven measured configurations by added inertia. Each gain
  and waveform combination occurs once per configuration where present.
  Exclude gain 8 from all development.
* Of 27 frequency sweeps, reserve five for fitting, three for validation,
  three for interval calibration and 16 for the primary drift test. Use the
  [listed gain and load pairs](../bench/waveshare/plan.py).
* Hold out all 27 nested sinusoids and the remaining 14 actuated gain-8
  recordings. Report all 27 unpowered **nothing** recordings separately.
  They have no commanded excitation and cannot earn a primary improvement.
* In total use 29 fit runs, nine validation runs, 13 calibration runs,
  57 primary tests and 27 passive diagnostics. The [manifest](../bench/waveshare/plan.json)
  commits the digest and role of every original file.

## Equal constraints

The matched baseline is the ST3025 version of upstream BAM M3 fitted
from scratch, using the same raw recordings, optimizer budget, causal
sampling and initialization as the challenger. The original Motion ID
0.1.0 wheel has no ST3025 implementation. Published BAM weights were
previously trained on this archive and are ineligible. Account for prior
knowledge of the controller and waveform design. The MD-300 work is
engineering history and supplies no fitted parameters.

Both methods get at most 1,024 whole-fit evaluations, one additional
pass through the band calibration runs, one CPU thread, 180 process CPU
seconds and 2 GiB of peak process RSS each. Count partial simulations as
full passes. Measure actual actor-critic training on the same policy,
starting weights, random streams and updates across 128 environments.
Compare median paired process CPU time per sample in 24 counterbalanced
blocks. The eligibility margin is 1.05 times M3. Give wall time, policy
updates and per-process memory too. The training task uses four 5 ms
physics ticks per decision. Calibration cost excludes development.

Use the first measured pose, stationary initial velocity and a hold of the
first command before the start. Use the last available goal and enable
at each 5 ms grid point. Only scoring labels may use interpolation.
Roll forward to the last whole tick. Never correct a prediction from a
later observation or supply the waveform identity, filename, future
commands or elapsed fraction to an online model. State all assumptions
about sensing, supply and initial state.

## Decision

Use development runs to choose an estimator and interval procedure.
Freeze the working code, calibrated parameters, thresholds and validation
selection in public Git before scoring test runs. If a challenger qualifies
on validation, report it alongside M3 whether it wins or loses.
The two primary measures are mean absolute final angle error on the
16 held-out sweeps and distance to 90% coverage on all 57 primary runs.
Weight each run equally, exclude time zero and record the interval width
and proper interval score defined in the [original plan](v02-protocol.md).
For a joint improvement require both primary measures to fall and the
interval score to improve, with no more than 5% increase in overall MAE or
last-second sweep MAE. Keep M3 by default if the challenger lacks support.
Report load-stratified sensitivity and each individual pair, including
losses. These are finite-sample results on one acquisition campaign.
Reserve any hardware policy claim for prospective physical trials.
