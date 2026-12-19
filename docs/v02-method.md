# How the 0.2 candidate works

[Prospective comparison](v02-protocol.md) · [Base dynamics](dynamics.md) · [Recording contract](recordings.md)

## Diagnose the failure before changing the step

The [0.1 hip data](https://github.com/nazeeh111/Motion-ID/blob/v0.1.0/results/trajectories.csv)
contain four sweeps with 0.007168 kg m² of added inertia. They account for
about 71% of the sum of absolute sweep endpoint errors. The last second is
particularly sensitive to the torque limit. In a [reproducible exploratory check](../results/v02/motivation.json),
rescaling the stall term from 0.621 to 0.720 Nm while holding the unsaturated
gains and damping fixed cut the hip sweep endpoint mean from 71.1 to
36.4 mrad. But it also raised the old validation MAE from 14.3 to
22.4 mrad. A globally larger motor is a poor explanation.

The new model retains the measured load, the 5 ms semi-implicit integration,
friction law and lag model. It allows a bounded change to the effective
torque curve at higher speeds. The effect is empirical. It could reflect
speed filtering, stiffness, supply losses or a timing error. It is unsafe
to infer an electrical rating from a fitted effective torque.

## One powered step

Use the [0.1 equations](dynamics.md#one-tick) through subtraction of the
deadband. Let v be the simulated angular velocity in rad/s. Use the two
dimensionless coefficients C and L stored in the speed response.

~~~text
r       = clip((abs(v) - 3) / 5, 0, 1)
c       = clip(80 C / kp, -0.10, 0.30)
l       = clip(80 L / kp, -0.15, 0.15)
request = active_error kp 0.001 (180 / π) kp_ratio - derivative v
limit   = 0.99 (1 + c r)
effort  = clip(request, -limit, limit)
torque  = stall (effort - emf (1 + l r) v)
~~~

The effort variable is shaft torque normalized by an estimated constant.
It can exceed one. No such value is sent to a motor. The firmware duty cap
remains 0.99. The inverse gain schedule is a design choice to damp changes
at high gain. The curve is inactive below 3 rad/s, fully active at 8 rad/s
and above, and absent while the drive is disabled. Drive-off braking,
friction, gravity and integration are unchanged. The runtime has no
trajectory label, horizon, observed current or measured velocity input.

## Estimate each output from scratch

The baseline is a refit of the M3 variant in 0.1. Use exactly the new
input files, in manifest order, for both the baseline and candidate.
A second control repeats the old acquisition plan at equal total recording
time. The reference script runs in the original wheel environment. It
adapts the new outputs to the original SI measurement and rig classes,
leaving every raw bus address intact. Compare digests of all grid signals,
objective values and the complete parameter vectors. Independently run the
upstream BAM simulator on both M3 fits with periodic reset disabled.

The candidate uses the following 1,024-evaluation allocation.

1. Spend 960 full evaluations on the original ten-parameter bounded M3
   search, with seed 42 and the same starting vector as 0.1.
2. Use 63 evaluations on the high-travel fit subset. Include records of at
   least one second with at least 3 rad/s of mean absolute command travel.
   The four sweeps satisfy this criterion. Every evaluation counts as a
   full pass even though it uses only these probes.
3. Spend one full traversal on final residuals and estimating the
   conditional error scale. Apply the separately measured calibration
   trajectories once each to calibrate two quantiles.

For the second step, evaluate C from −0.10 to 0.30 and L from −0.15
to 0.15 in increments of 0.05. For each probe compute whole-run MAE,
last-second MAE, absolute endpoint error and RMSE in radians. Minimize
the mean across probes of the expression below, with the penalty added once.

~~~text
MAE + 0.60 last_second_MAE + 0.10 absolute_endpoint + 0.25 RMSE
    + 0.50 rad ((C - 0.15)² + (L - 0.10)²)
~~~

The curve, its bounds and the regularization center are engineering priors
from the retrospective hip study. This is additional prior information.
No previous fitted vector initializes the search. The response assumes
the same mechanism over a limited gain range. With too few probes or a
budget below 256, automatic fitting uses M3 and a constant band. Explicit
profile fitting rejects those conditions. The optimal full-budget vector
can differ from the base stage of the profiled fit.

## Report uncertainty during simulation

For each post-initial tick use the latest applied command u, its enable bit,
the new simulated angle q and velocity v and the previous simulated velocity.
The two exponential averages start at zero. The position target is in
radians, inertia in kg m², velocity in rad/s. Both averages use the physical
5 ms clock, even when a policy issues one action every four ticks.

~~~text
J = min(1.25, 140 added_inertia)
g = abs(u - q)
d = enabled · g kp 0.001 (180 / π)
a = 0.95 a_previous + 0.05 min(abs(v - v_previous) / 1.5, 1.5)
b = 0.95 b_previous + 0.05 min(d, 1.5)
x = [1, min(abs(v)/8, 2), min(4g, 1), clip(d - 0.6, 0, 1), a, b]
~~~

The fit uses each component of x and its product with J. Fit nonnegative
coefficients to absolute errors with a 0.002 rad floor and ridge penalty
0.004. Use equal mass per trajectory. Repeat once with inverse-scale
weights floored at 0.004 rad. Clip residuals at 0.140 rad **only in this
auxiliary regression**. The scale estimator sees fit errors. It cannot
feed back into torque.

On separate calibration runs, give each trajectory unit weight, then
condition on the applied drive state. With drive on, use the 90th percentile
of absolute residual divided by the predicted scale, times the live
scale. With drive off, use the 90th percentile of absolute residual
directly, because the inactive setpoint can be far from the falling load.
If one mode is absent, the export flags pooled fallback and uses the
pooled calculation for that mode. The starting angle is given, so its
adaptive radius is zero and scoring starts at tick one. Neither a
distribution-free guarantee nor a joint trajectory confidence region
is implied.

The 0.2 JSON contract identifies the output, response and interval.
State version 2 adds both averages and the last applied drive flag.
The state key checks the rig, plant, speed curve and interval function.
A reset clears the selected histories. A snapshot transfers numerical
state, without a measurement update. A restored state reproduces the
next prediction and the current half-width. Legacy hip files retain
their version 1 format and keys.

## Qualification before opening the test set

Use the nine side, eight knee and nine hip validation runs. Each output
has three dedicated validation frequency sweeps. Require a lower sweep
endpoint mean and lower final-second sweep MAE than the matched M3 control.
Allow at most a 5% increase in overall validation MAE, with no increase in
overall 90% interval score. Apply the [predeclared runtime limit](v02-protocol.md)
to the profiled candidate. Keep M3 as fallback. Among qualifying models
minimize the following validation loss.

~~~text
whole_set_MAE + 0.50 sweep_MAE + 0.25 sweep_final_second_MAE
              + 0.10 sweep_absolute_endpoint
~~~

The 12-parameter extended model, native MuJoCo position actuator, official
MuJoCo SysID fit and causal history MLP use the [0.1 definitions](protocol.md).
The two trained controls with their own optimization procedures retain the
original 22 SysID iterations and 160 neural epochs under the common ceilings.
They and the extended model receive exactly the mixed fit files. The
nominal model has no fitting stage. None starts with external fitted weights.
Published BAM M3 and M6 weights are separate overlap diagnostics. The
same profiled predictions with a constant interval isolate the contribution
of interval design. Neither diagnostic participates in selection.

Use the heaviest available rig at gain 40 on each output for offline demos.
These are individual stress cases. Show population results separately. Per-output study results retain
all the other test trajectories, including unfamiliar abduction and gait.

## Runtime experiment

Hold the training workload fixed. Each arm uses 128 float64 CPU environments,
40 policy decisions per episode and four 5 ms ticks per decision. For each
of 24 paired blocks, run four complete actor-critic updates. Each arm
therefore executes 491,520 timed samples per output. Use seed 42 for the
initial network, seed 43 for two warm-up updates, then the same fresh
noise stream across arms at each block. Keep the optimizer and weights
from the preceding block. A policy update starts new episodes. Test
accuracy uses an entirely separate runner with one start per recording.

* **v01** runs the original 0.1.0 implementation on the mixed-schedule M3
  calibration. The common adapter gives it the actual gain, load and
  initial conditions in SI units. This is the registered runtime reference.
* **matched** runs the same M3 parameters through the optimized CPU code.
* **point** runs the profiled plant through that code without the interval.
* **profiled** updates the interval history every tick and emits the current
  half-width at the end of each four-tick hold. The policy only gets
  angle, scaled velocity, target and position error in all four arms.

The [driver](../bench/upgrade/performance.py) rotates order in a balanced
Latin square six times. The [training loop](../bench/policy.py) includes
episode reset, a stochastic policy with one 32-unit hidden layer, feedback
and reward collection, discounted returns, gradients, norm clipping and
Adam. Dynamics remain outside autograd. Compare losses, rewards and updated
weights for both pairs of identical plants. Report CPU seconds, elapsed
seconds and median ratios of paired block durations. The ratio of two
marginal median throughputs need not equal a median paired ratio. Peak
RSS includes Python, shared libraries and the optimizer. Separate processes
run five timed blocks apiece for the v01 and profiled memory comparison.

A precursor using extra NumPy wrappers ran 12 paired blocks. The hip CPU
time ratio was **1.05018**, above 1.05. We retained the three
[pilot](../results/v02/pilot-training-hip.json) reports, removed the
wrappers from the hot path and measured every output again with 24 blocks.
The final call passes contiguous PyTorch buffers to the same numerical
kernel. It holds references for the lifetime of the call and writes to
fresh storage. Only the latter implementation is eligible for release.
The threshold, training problem and primary time measure stayed fixed.

## What is frozen

The [initial plan](https://github.com/nazeeh111/Motion-ID/commit/bfb0dad8415cf534ea2da3f7552eb3ede0d35b53)
predates fitting on the two fresh outputs. The additional qualification
rules here were developed with validation data. The [selection commit](https://github.com/nazeeh111/Motion-ID/commit/8cf24222e9a3a530a004eea28a9a01302373a258)
fixes the selection, every candidate, all constant and conditional
bands, timing blocks and scoring code. The [manifest generator](../bench/upgrade/freeze.py)
checks committed bytes through Git, includes digests for BAM sources and
published parameters, then pins the manifest in a [second revision](https://github.com/nazeeh111/Motion-ID/commit/70fb151ea7fcac413fc92844bc2db19fbc8165a2). The
benchmark rechecks this pin before reading test trajectories. This guards
against accidental changes in a trusted checkout. The public Git history
is the independent reference for the decision.

As diagnostics, perturb the payload mass and its own inertia together by
±5%, the arm length by +2 mm when present, the encoder reference by ±0.5°,
the goal by one additional 5 ms delay and the initial speed using the
first controller reading. For the encoder test, shift both initial pose
and labels together. Also disable the selected speed curve while keeping
its base fit. Each perturbation starts again at time zero. None feeds
into training, selection or the shipping model. A change under one of
these assumptions measures sensitivity, without proving a physical cause.

## Development cost and limitations

This is a per-calibration comparison. During development we examined old
hip tests, varied the speed law, compared interval features and used the
new **fit and validation** partitions repeatedly. Initial global interval
calibration gave 97.0% coverage on side validation, with excessive width.
We changed calibration to distinguish whether the drive was on or off.
The new calibration and validation records therefore inform engineering
choices. The reserved 169 test trajectories are for final evaluation.
Search budgets cover one fit of a chosen procedure. They exclude human
development work, alternate research runs, benchmark repetitions and
compiling the C code in the child process. Reports give process CPU time,
child CPU time for principal fits, wall time and RSS separately.
Supplemental controls use a measured calibration replay in a separate
process. Their reports add fit and calibration CPU and wall time and take
the larger peak RSS. Full train and calibration passes exclude archive
decoding, benchmark scoring and report serialization. An additional
original-wheel run and an upstream BAM check verify the point-estimator
reference. They are verification costs, outside the per-device comparison.

A high score on one load can reflect a mismeasured moment of inertia.
Shaft flex, backlash and encoder lag can mimic changes in motor damping.
Voltage at the actuator and true link angle were not independently measured.
The [physical trial design](physical-trials.md) calls for independently
instrumented trials and new modules before attributing these effects to
specific components or claiming hardware policy transfer.
