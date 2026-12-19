# Recording card

## The three outputs in 0.2

The [BAM controller description](https://github.com/Rhoban/bam/blob/a3d02daa3d97c0af5736bc9f47b3209537db7141/bam/mangdang/README.md)
distinguishes side abduction (bus 7), outer coaxial hip (bus 8) and inner
coaxial knee (bus 9, rod drive). The public [raw ZIP](https://github.com/mangdangroboticsclub/bam/releases/tag/md300-data-v1)
contains 489 separate pendulum runs. The 0.2 [assignment](../bench/upgrade/plan.json)
keeps gain 120 and whole output-specific motions outside development.
The controller, signal units, drive bit, clock alignment and initial
state below apply to all three. The fresh outputs are **different gear
trains**. Do not apply a calibrated hip plant to a knee or a side output.

| Output | Modules in this archive | Runs | Raw frames | Grid steps | Median / max spacing | Median / max input age |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Side | 1 only | 163 | 211,605 | 194,940 | 4.622 / 9.385 ms | 2.298 / 8.952 ms |
| Knee | 2 only | 158 | 218,796 | 194,973 | 4.464 / 9.225 ms | 2.219 / 8.804 ms |
| Hip | 1 and 2 | 168 | 230,727 | 207,329 | 4.497 / 9.183 ms | 2.244 / 8.674 ms |

The [full clock and load audit](../results/v02/audit.json) reconstructs
every grid and records eight load cells per axis. Here a cell denotes a
module and load combination. An unloaded shaft, a bare arm and six
payloads are represented per new output. Arm lengths range from 100 to
150 mm when present. Attached masses range from 61.22 to 257.13 g on side
and 61.22 to 257.19 g on knee. Each payload center is 20 mm beyond the
arm. The audit records the rod mass, mass moments, gravity amplitude
and payload inertia for every cell and checks them against the publisher's
processed equivalent. Only the raw **geometry_** fields supply model inputs.

A raw frame carrying a changed goal sometimes falls between grid samples
and is superseded by a later frame. The audit counts 13,338 such unused
frames on side, 16,193 on knee and 15,718 on hip, including the tail.
For enable changes the corresponding counts are five, three and one.
An unused frame does not necessarily mean its state is lost. A later
frame may still carry the same value. No run was excluded for this reason.
Largest absolute first reported speed was 1.771 rad/s on side, 0.448
on knee and 0.821 on hip. Initializing with that reading changes fresh
sweep endpoints by less than 0.001 mrad on average. Reported potentiometer
zero settings also vary within each module. Onboard measurements alone
cannot separate re-zeroing, compliance and effective actuator delay.

## Why the original study used the hip servo

The [MD-300-150 release](https://github.com/mangdangroboticsclub/bam/releases/tag/md300-data-v1)
contains raw angle targets, enables, sensor readings, firmware readback and
measured load geometry. The [recorder](https://github.com/Rhoban/bam/blob/a3d02daa3d97c0af5736bc9f47b3209537db7141/bam/mangdang/record.py)
and [rig](https://github.com/mangdangroboticsclub/md300-bam-rig) describe the experiment.
These let us reproduce the joint dynamics without estimating six interacting
links, gravity torques and a controller at the same time.

The archive SHA-256 is
`d0ad06eb792c02e94801a91a8fd85c342af4a6f2f82b99c413e2f5c1ebbdf1f6`.
The [manifest](../bench/split.json) gives every raw member, assigned role and
digest before and after conversion. [Example extraction](../bench/example_data.py)
shows which public data were transformed. The controller documentation and
raw release are from related builds. The recorded Git field is empty, so
the exact firmware and recorder commits remain unknown.

## Signal contract

| Quantity | Interpretation and treatment |
| --- | --- |
| Clock | Each raw file is a separate run. Timestamps are host seconds. The command and associated lag-one reply share a frame stamp. The recorder describes the midpoint of the transaction and associates the returning state with the preceding frame. No additional frame shift is applied. |
| Input | `goal_position` in radians and Boolean `torque_enable`. We recompute duty from the setpoint and predicted state. Drive-off retains braking. |
| Controller | MD-300 outer coaxial hip output, bus address 8. AT32 voltage control mode 1, nominal 12 V, PWM scale 0.001 per degree per gain, maximum duty 0.99, 1500 mA command cap. P gain 40, 80, 120 or 160. D register 400, I register zero. Gains are firmware numbers. |
| Geometry | Vertical single-axis pendulum, down at zero. Positive angles use the upstream counterclockwise convention. Use `geometry_*` in metres, kilograms and kg m². The raw convenience length and mass can disagree with measured geometry. |
| Observation | The position in radians comes from a potentiometer. There is no independent link encoder. The logged zero and scale use 0.1° units. Full travel setting 310°. Position quantization and filtering affect comparisons. |
| Excluded signals | Speed in rad/s, controller current in mA (`load`), reconstructed duty, hold error, reported temperatures and supplied voltage setting do not drive the primary model. Voltage sag at the terminals is unmeasured. |
| Initialization | First raw position, zero velocity, previous goal equal to the first goal. No estimated history from later samples. A pre-roll hold motivates zero velocity, but the largest absolute first reported speed is 0.821 rad/s. A separate sensitivity run uses that first speed only. |

### Original hip timing audit

[Audit output](../results/audit.json) covers 230,727 raw samples in 168
files, or 1,037.057 s between first and last stamps. Each file begins 10.89
to 13.39 ms after its nominal origin. Subtract its first stamp before
resampling. Never extrapolate back to zero.

| Time quantity | Median | 99th percentile | Maximum |
| --- | ---: | ---: | ---: |
| Raw sample spacing | 4.497 ms | 4.973 ms | 9.183 ms |
| Age of latest available input at grid tick | 2.244 ms | 4.591 ms | 8.674 ms |
| Unintegrated tail after last whole tick | 2.530 ms | 4.835 ms | 4.947 ms |

Motion ID uses a 200 Hz grid. The latest frame at or before each tick
sets the goal and enable. The sole boundary tolerance is 0.5 picoseconds
for representation noise. Only position **labels** use linear interpolation.
A tick may miss a sub-grid command change. This trades timing detail for an
explicit causal simulator contract. Every full interval in the 1,036.645 s
grid is used. There are no clips, midpoint restarts or warm-up exclusions.
A reported delay includes sampling and timestamp conventions as well as
firmware and sensing. Do not add the median input age as a second correction.

### Original hip loads

Each of eight combinations contributes 21 recordings. The 79.99 and 80 g
loads belong to different modules. Module identity stays out of the model.

| Module | Arm length (mm) | Arm mass (g) | Payload (g) | Payload inertia about its center (kg m²) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 100 | 16.18 | 0 | 0 |
| 1 | 100 | 16.18 | 120.03 | 0.0000571 |
| 1 | 150 | 21.36 | 79.99 | 0.0000377 |
| 1 | 150 | 21.36 | 238.53 | 0.0001144 |
| 2 | 0 | 0 | 0 | 0 |
| 2 | 100 | 16.18 | 61.36 | 0.0000287 |
| 2 | 125 | 18.72 | 160.78 | 0.0000768 |
| 2 | 150 | 21.36 | 80 | 0.0000377 |

The payload center is 20 mm past the arm tip where a payload exists.
For every nonempty setup, the independently computed gravity moment agrees
with the publisher's processed equivalent. Maximum inertia discrepancy was
below 10⁻¹⁸ kg m². For no load, use zero load moments and keep rotor inertia.
The processed files use a negligible placeholder mass in that case.

## NVIDIA Anchor-Lab assessment

The [SO-101 file index](https://huggingface.co/datasets/nvidia/Anchor-Lab/tree/main/data/so101_arm_50motion)
lists 42 train and eight held-out filenames. The [dataset card](https://huggingface.co/datasets/nvidia/Anchor-Lab)
describes a long-form schema and leaves some field-specific units and timing
details open. Preserve filenames even when a dataset loader gives one split.

We read the [actuator bandwidth training file](https://huggingface.co/datasets/nvidia/Anchor-Lab/blob/main/data/so101_arm_50motion/so101-sysid-50motion-train-actuator-bandwidth.parquet).
[Results](../results/anchor.json) cover 1,873,752 scalar records, six joints
and 48 fields. Each joint has 6,000 commands over 119.972 s and 43,756 angle
observations. For the elbow the median spacings are 16.862 and 2.092 ms
respectively. Six readings precede the first goal. A row-by-row join would
pair the wrong times. The elbow's previous-command tracking MAE was 0.02811
in the file's native units. This measures raw tracking. We have no SO-101 prediction score.

The elbow and jaw commands have correlation −0.9994 in this experiment.
The rotation and wrist pitch commands are similarly coupled. The sample
cannot independently distinguish cross-joint effects, motor lag, sensor
filtering and link dynamics. A field called `tau_abs` also lacks signed
torque direction. The six command and position channels are promising for
a future arm model once the unit map, payload, controller, full kinematics,
clock alignment and initial state are independently established. No SO-101
accuracy or transfer result follows from this single file.

To reproduce the audit with DuckDB 2.0.1, download the linked Parquet file
and pass it to `python -m bench.anchor PATH.parquet`. The script verifies
its digest, subtracts integer nanoseconds before conversion and rejects
missing data and repeated per-field stamps.

## Sources and reuse

The [MangDang release repository license](https://github.com/mangdangroboticsclub/bam/blob/md300-data-v1/LICENSE)
and [Rhoban BAM](https://github.com/Rhoban/bam) are Apache 2.0. See
[NOTICE](../NOTICE) for credit and transformations. Anchor-Lab is credited
to NVIDIA, 2026. Only measurements of that sample and the audit code are
included here.
