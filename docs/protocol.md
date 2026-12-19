# Evaluation plan for the MD-300 hip

> This page covers the previous hip study in [v0.1.0](https://github.com/nazeeh111/Motion-ID/tree/v0.1.0). See the [v0.2 protocol](v02-protocol.md) for all three outputs.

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

## Contenders and ceilings

The common identification allowance is 48 fit runs, one CPU thread, 1,024
passes through the fit set, 180 process CPU seconds and 2 GiB peak resident
memory per fit process. A pass means one candidate evaluated on all runs, one
finite-difference column on all runs, or one neural epoch. These units have
different costs. Retain actual counts and times. Process timing excludes module
imports outside the timer, preprocessing and child compiler CPU. Wall time
includes the compiler when invoked inside fitting. Validation, band fitting and
test evaluation have separate roles. No pretrained optimizer or learned weights
enter the matched fits. Models do share engineering priors, including the
published controller form, structural assumptions, approximate parameter
ranges and nominal constants. Record nine validation and nineteen calibration
runs as additional data effort.

* **Nominal** uses MuJoCo position control, torque saturation, passive joint
  damping and Coulomb friction. Its values are estimates from nominal BAM motor
  constants and a declared 0.01 Nm friction assumption. No search.
* **SysID** uses the same plant and MuJoCo 4.0.1's native SysID optimizer.
  It adjusts inertia, P and D gains, damping, friction, torque ceiling and
  fractional delay with box constraints. Use a smooth approximation to
  absolute error and retain the lowest training MAE evaluated. Drive-mode
  changes carry the entire physical state into the next segment. Disable
  solver warm-start in both nominal and identified models.
* **BAM M3 refit** uses our bounded covariance search with the same parameter
  ranges and seed as the extended variant. It ties motor and external load
  coefficients and fixes the unpowered brake scale to one. Score it with
  upstream BAM with simulated control. Cross-check against our executable
  model. The distributed M3 and M6 models are overlap diagnostics only.
* **Motion** frees the two constraints above. It uses 12 effective parameters
  versus 10 for M3. Both use 1,024 candidates and the same fast C99 loss.
* **History MLP** learns a nonlinear correction to a filtered target from
  the command, enables, nine causal filter states, initial pose decay and
  rig features. Two 48-unit SiLU layers, AdamW, 160 epochs, no pretraining.
  Training and prediction never use lagged measured outputs.

Reserve quantitative claims for this bench, split and declared budgets.
The calibration band is the 90th percentile of absolute residuals, with
equal total weight per calibration run. Report marginal coverage and width.
For paired contrasts resample eight module and load cells with replacement
5,000 times using seed 42. Show the descriptive spread and per-run wins.
Two modules and repeated conditions do not support population inference.

## Runtime experiment

Measure 128 environments, four 5 ms physics ticks per policy decision and
40 decisions per episode. Use setpoints from fit runs as tracking references.
Sample a Gaussian action from a 32-hidden-unit actor and critic, accumulate
discounted returns, backpropagate and step Adam once per episode. After two
warmups, time five blocks of four full updates in each process. Include
explicit episode resets, action generation, physics, reward, gradients and
weight updates. Record process high-water RSS including libraries. Use the
same initialization, seeds, policy and feedback schedule across methods.
Compare implementations of the same fitted dynamics separately from
different models. The CPU accelerator holds the action across four ticks.
Test one-tick transitions and accumulated state against the ordinary path.
Timing is local. Training samples and simulated ticks have different units.
No policy from this experiment is authorized for hardware.

The SysID budget is 22 iterations, counting each residual column as a
candidate. An initial convergence run using the same training recordings
spent 321 residual calls, including a long damping search with negligible
step size. Capping the rerun at 22 iterations used 184 calls and returned
the same parameter vector and training error. This is a training-only
stopping decision. No validation or test results influenced the cap.
Fit reports bind the parameter file by SHA-256. Recompute all budget and
split checks before validation and reject a changed file before testing.

The matched runtime comparison repeats all six orders of three M3 paths
twice. Each path has its own policy, optimizer and environment. Reset the
random stream to the same block seed per path, then train for four updates.
Only the order and the simulator implementation differ. Compare parameter
vectors, loss and rewards as well as throughput. The rate ratio is calculated
within each block before taking the median. Independent process runs provide
RSS and a second view of timing. Different scheduling can change wall rates.

For public examples, use the first chronological recording from each test
group. The three filenames are fixed in [the extractor](../bench/example_data.py).
The public three-run calibration walkthrough has its own small validation case.

More details on the [reference results](results.md), [recording clocks](recordings.md)
and [steps to reproduce](reproduction.md) are available with this protocol.
