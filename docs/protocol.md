# Evaluation plan for the MD-300 hip

The experimental unit is a whole raw JSON file from the id_2 output of
[md300-data-v1](https://github.com/mangdangroboticsclub/bam/releases/tag/md300-data-v1).
Use all 168 recordings. Compare using one joint angle and a stationary
initialization. Never use measured speed, current, duty, hold error, temperature,
module identity or subsequent angles to drive the simulation. Use the recorded
goal, torque enable, rig and gains. State persists even while drive is off.

## Split before fitting

1. Exclude every gait_hip and sin_time_square run from all development. Report
   them separately as unfamiliar motion families, including gain 120.
2. For the remaining three families, keep every kp 120 recording as a separate
   test of an unfamiliar gain. Keep repeats in the same cell.
3. Rank the eight distinct module and load settings lexicographically by
   module, arm length and payload mass. Let f be the zero-based index in
   lift_and_drop, sin_sin, up_and_down and k the index in 40, 80, 160.
   For each cell take (rank + 3 f + k) modulo 8. Use 0 for validation,
   1 and 2 for uncertainty calibration, and 3 through 7 for fitting.
4. Select by mean whole-trajectory MAE on validation, before using test
   scores. A baseline can win. Calibrate empirical intervals on the separate
   calibration runs. Report test outcomes even for poorly calibrated models.

## Endpoints

Score all 5 ms ticks after initialization through the last complete interval.
Use a previous-sample hold for inputs starting at the first raw sample. Use
linear interpolation for angle labels only. Report equal-trajectory averages
in radians, absolute endpoint error, signed drift and errors at multiple
elapsed horizons without reinitialization. Compare fit data seconds, search
and timing budgets, training throughput and peak process memory. Report prior
training separately. BAM's distributed weights used the release logs, including
members of our test set. Exclude them from model selection and matched claims.

These are repeated runs on a shared bench. They cannot show transfer to a
physical policy or generalization to a different robot.
