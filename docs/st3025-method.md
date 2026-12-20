# Waveshare ST3025 · recording and model card

This study follows the [public test plan](https://github.com/nazeeh111/Motion-ID/commit/9623d75d1b7658a99ccc6e35651314ac10dd14e5).
The purpose is to test an alternative treatment of rapid reversals on
an independent servo. The earlier MD-300 comparison remains a separate
experiment. Do not pool the effects.

## What was recorded

Use the [135 public runs](https://github.com/i1Cps/duck_mini_pro_headless/releases/tag/st3025-bam-data-v1)
from a 12 V Waveshare ST3025 on a pendulum stand. SHA-256 for the source
ZIP is **ae103fe4f05d825005944a860c5de0a0505cd629698b3b54f1f8ff0404120017**.
The [recorder at the data tag](https://github.com/i1Cps/duck_mini_pro_headless/blob/st3025-bam-data-v1/bam_bench/record.py)
documents the serial bridge, pose hold, controller and sensor conversion.
The exact recording firmware revision cannot be established from the
JSON headers. Treat these as one campaign, without an independent link
encoder or evidence of multiple production units.

| Setting | Interpretation |
| --- | --- |
| Command | Position in radians. Use the logged floating goal and actual drive flag. The hardware rounds goals to register steps. The model never substitutes an analytic waveform. |
| Sensor | The shaft coordinate is relative to a manually aligned downward zero, with 4,096 steps per revolution. One step is about 1.534 mrad. Positive rotation follows the logged register convention. |
| Time | Host monotonic seconds at the midpoint of the sensor transaction. A powered goal is written before that read. Command and encoder clocks are not independently timestamped. |
| Controller | Position P register 4, 8, 16 or 32. I and D zero. Firmware speed and acceleration profiles disabled during logging. The normalized duty limit of 1 is the BAM assumption. |
| Supply | Use the per-session voltage in the run header, 11.8–12.2 V. Ignore later bus readings, temperature, speed and load. The latter is a controller register signal with no independently verified torque scale here. |
| Initialization | First measured angle, zero speed, eight prehistory slots filled with the first goal. The recorder describes a 1.5 s settling interval. An unmeasured initial velocity remains possible. |
| Disabled | Apply zero motor torque. Gravity, armature inertia and mechanical friction remain. The 27 fully passive acquisitions form a separate diagnostic. |

Raw sample spacing varies with drive state and communication. The median
within a file is about 3 or 6 ms. Across source clocks, the shortest
and longest consecutive spacings are 2.882 and 6.373 ms. The first
timestamp ranges from 1.537 to 4.852 ms. Subtract it, retain complete
5 ms intervals and use the latest goal and enable available at each
grid time. Interpolate positions solely for scoring. On a grid with N
samples there are N−1 predictions after the shared initialization.
One sample can contain a goal that preceded the measurement by part
of a transaction. The fitted delay can absorb this convention.

The gain-8 runs were also held out by the data publisher. The published
BAM parameters otherwise overlap these recordings. No distributed vector
is used for either fit. Assignment uses the [headers and clocks](../bench/waveshare/plan.py).
Seven load combinations are ordered by added inertia.

| Rank | End mass kg | Rod mass kg | Pivot distance m |
| ---: | ---: | ---: | ---: |
| 0 | 0.004 | 0.046 | 0.157 |
| 1 | 0.004 | 0.055 | 0.208 |
| 2 | 0.004 | 0.065 | 0.272 |
| 3 | 0.528 | 0.055 | 0.205 |
| 4 | 1.082 | 0.046 | 0.153 |
| 5 | 0.528 | 0.065 | 0.271 |
| 6 | 1.082 | 0.055 | 0.2075 |

Rank 6 has no gain-32 trial. For the release example choose the gain-8
frequency sweep at rank 5, the highest inertia with all four gains present.

## One transition

For rod length L, its mass m and the end mass M, added inertia is
**(M + m/3)L²**. Gravity moment amplitude is **9.80665 (M + m/2)L**.
Let J include the fitted rotor armature, q be radians, v rad/s, V the
header voltage, A the 12 V stall scale, K the effective torque per gain
and radian, B the powered drag coefficient. Use the same voltage drive
and friction law as [upstream M3](https://github.com/Rhoban/bam/tree/a3d02daa3d97c0af5736bc9f47b3209537db7141/bam/waveshare),
then test an optional additional symmetric torque limit T.

~~~text
h         = 0.005 s
i + f     = delay_s / h                 where i = floor(delay_s / h)
goal      = (1−f) u[k−i] + f u[k−i−1]  with held prehistory
duty      = clip((goal−q) kp K/A, −1, 1)
motor     = enabled[k] (A V/12 duty − B v)
limited   = clip(motor, −T, T)           for the challenger only
gravity   = −amplitude sin(q + zero)
budget    = dry + load_friction |motor−gravity| + viscous |v|
friction  = clip(J v/h + motor + gravity, −budget, budget)
v_next    = v + h (motor + gravity − friction) / J
q_next    = q + h v_next
~~~

For the challenger, use the limited torque in both the friction budget
and the joint update. The extra bound limits reversal torque when
commanded voltage and back EMF would otherwise add. It is an empirical
model parameter. It does not establish a measured current cutoff or a
hardware operating limit. Static friction on light arms, gear play,
payload moment error, encoder filtering and supply droop can also
produce apparent changes in acceleration.

The [BAM adapter](../bench/waveshare/reference.py) maps A, B and K back
to a motor constant 12B/A, resistance 12 times that constant divided
by A, and error gain ratio K/(0.166 A). Both M3 fits are checked in the
upstream simulator with periodic resets disabled. A compiled C99
trajectory is also compared with the scalar equation. The MuJoCo version
creates the equivalent hinge and applies motor torque minus friction,
leaving gravity and integration to the engine. The learning backend
provides float64 PyTorch equations and fused CPU holds. JSON state
includes the eight recent goals, q, v, last drive bit, tick and a
compatibility key for this plant, interval and rig. The width follows
from this state. A hold updates the command delay line on every tick.

## Matched development

The primary baseline minimizes the average of each complete run's
post-initial MAE. Both the weighted M3 control and the challenger add
half of the mean of the following expression on high-travel fit runs.

~~~text
MAE + 0.25 last_second_MAE + 0.08 absolute_endpoint_error
~~~

Use at least one second and at least 3 rad/s mean absolute goal travel
to identify the probes during fitting. This selects five fit sweeps.
It never selects a dynamics mode at runtime. The two M3 controls use
1,024 evaluations. The challenger uses 1,023 plus a residual pass.
All three use the same seeded covariance search, starting vector and
ranges for their nine common parameters. The tenth parameter starts
at 4 N m. All bounds appear in [the plant source](../src/motion_id/st3025/plant.py).
Reference nominal MuJoCo, its SysID refit and the causal history network
provide additional context. They are independent of the release gate.

* Nominal and identified position controls use the same native geometry,
  an implicitly integrated PD actuator with a force bound, passive
  joint damping, Coulomb friction and a fractional command delay. The
  nominal stall and velocity coefficients use the published electrical
  initialization. When off, the drive gains go to zero. Each change in
  mode carries forward the complete MuJoCo state.
* The official MuJoCo optimizer uses 22 iterations at most, a smooth L1
  residual, a 512-evaluation safeguard and the best whole-run MAE visited.
  It starts with the nominal rotor inertia at the lower bound. The solver
  warned about the boundary initialization. Only the observed fit is claimed.
* The same 48-unit history MLP as the MD-300 control uses the causal command
  filter bank, a decaying initial pose, enable, gain divided by 32, added
  inertia times 20 and gravity moment divided by two. It receives no
  post-initial sensor input. It trains for 160 epochs with seed 42.
  The receipt counts optimizer epochs. Include the final pass to score
  the fit set for 161 total fit traversals, plus one calibration pass.

All costs include the subsequent one-pass interval calibration. Use
128 environments and the [same actor-critic workload](v02-method.md#runtime-experiment)
across M3, weighted M3, the challenger and its point-only control. This
compares end-to-end training time with the **current M3 implementation
for the same servo**. Version 0.1 did not support this device.

## Empirical 90% bands

For all fixed-width controls, use the weighted 90th percentile of
absolute errors on 13 separate calibration runs. Give each run equal
mass. For the challenger fit a nonnegative scale to the 29 fit trajectories.
Let g equal absolute error between the most recently applied input goal
and the resulting simulated angle. The scale features are a constant,
disabled flag, disabled times min(1,20 × added inertia), and the following
four values while powered.

~~~text
min(2, |v|/8)
g
clip(0.2 g kp − 0.65, 0, 1)
|sin(q)| gravity_amplitude / (0.5 kp)
~~~

Use two nonnegative ridge solves with penalty 0.002, a 0.003 rad floor
and a 0.30 rad cap on the auxiliary regression target only. The second
pass divides trajectory weights by a preliminary scale floored at 0.005.
Use a weighted 90th percentile of absolute residual divided by live scale.
For powered motion use the powered subset. For disabled motion use the
pooled quantile to avoid a tail estimate from a handful of drops.
One lightly loaded drop is particularly sensitive to stiction. No error
is clipped when calibrating, scoring coverage or scoring misses.

The two multipliers do not enforce 90% coverage on all samples or on
disabled motion. Report achieved coverage by mode. A tick gets mass
1 / (run count × predicted ticks in its run). Divide the hit mass in
each mode by the total mass of that mode, using the flag at the start
of the transition. The development check replays fixed parameters for
verification, outside calibration. There is no guarantee for new runs,
a whole trajectory, a new motor or a different load distribution.

These choices reflect development work on fit, validation and calibration
signals. We compared loss weights, search ranges, powered speed dependence,
torque limiting, smoothing and interval features. A more elaborate curve
could further lower validation endpoints but hit a parameter bound and
had worse aggregate validation MAE. The simpler torque-limited proposal
was retained for confirmation. The test uses the registered independent
runs only after committing the choice. The budgets apply to one complete
calibration, excluding alternate research trials and evaluation.

## Validation decision

[All six checks passed](../results/st3025/selection.json). Carry the
torque-limited model forward unchanged for the registered comparison.
The [independent calculation](../bench/waveshare/check_validation.py)
reconstructs the decision with equal weight per acquisition, verifies
load and waveform membership, and compares the width used to score
each tick with the interval produced online. Its largest position and
radius discrepancies across three models and nine validation acquisitions
were below 1.3 × 10⁻¹⁵ rad and 1.5 × 10⁻¹⁶ rad, respectively.

| Development panel | Method | Overall coverage | Powered | Disabled |
| --- | --- | ---: | ---: | ---: |
| Calibration | M3 | 90.07% | 97.89% | 67.32% |
| Calibration | Limited | 85.28% | 90.01% | 71.55% |
| Validation | M3 | 95.81% | 96.51% | 93.36% |
| Validation | Limited | 89.87% | 89.21% | 92.19% |

These [conditional estimates](../results/st3025/development-check.json)
depend strongly on the panel. The 90% target describes the intended
use across runs. In particular, the disabled calibration samples show
substantial undercoverage. The interval rule stays fixed for testing.

## Stationary signals discovered at import

The [first pinned loader](https://github.com/nazeeh111/Motion-ID/commit/4897a2acb08f7d378dcdc1c1c899f7a8b671ad78)
stopped at the duplicate-signal check before computing any test scores.
All 135 raw file digests differ. After sampling, two pairs of unpowered
acquisitions have identical constant goal, drive and encoder sequences.
They are at load ranks 0 and 1 for gains 4 and 16. The 27 unpowered
diagnostics thus have 25 distinct sampled signals.

The [acquisition adapter](../bench/waveshare/acquisitions.py) checks
the two exact signal digests, verifies the load pairs, zero drive and
constant readings, and retains every original file in its original order.
It enforces distinct signals jointly across **all 108 non-passive runs**,
including fitting, calibration, validation and testing. This import
correction was made after opening the files and before computing scores.
The original seal, model bytes, evaluator, thresholds and test assignments
are unchanged. No passive run contributes to the decision.
