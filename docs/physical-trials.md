# Physical validation protocol

**Status — proposed, unexecuted.** This is an experimental design for a
qualified robotics lab. Motion ID has no hardware driver. The fitted numbers
do not define a safe operating envelope. A policy result in simulation is
insufficient evidence for a hardware deployment.

## 1. Freeze a test plan before acquiring data

Name the hypothesis, device, firmware, fixture, workloads and primary metric.
Freeze the Git commit, parameter JSON, calibration data hashes, controller
code and seeds. Predeclare the allowed acquisition time, fitting compute,
memory and real-time latency. Plan paired comparisons against the strongest
validated alternatives. Include an independent module and a session on a
different day. Repeat trials on the same device to estimate repeatability.
Use pilot repeatability to set an effect size and sample count before the
confirmatory trial. Record all starts, including early stops.

For the identification trial the primary outcome is whole-trajectory MAE
of independently measured output angle. Predeclare tolerated bias, maximum
excursion, tail error, loss of synchronization, late commands and interval
undercoverage. For later policy trials choose a separate task outcome and
a minimum useful difference. Count safety interventions as failures.

## 2. Prepare an instrumented, isolated stand

A competent operator should perform a site-specific risk assessment and
verify guarding, fixture retention, travel clearance, fail-safe isolation,
remote stopping and the manufacturer's electrical, thermal and mechanical
limits before energizing. Keep people outside the swept volume. Account for
a falling mass even when the drive is disabled. Isolate stored energy before
changing loads. Use independent limits and a supervisor that can stop the
test if the host fails. The lab must set its stop thresholds independently
of the software. Do not replay public setpoints directly on hardware.

Useful starting points are the [documented rig](https://github.com/mangdangroboticsclub/md300-bam-rig)
and OSHA's [robot safety and risk assessment guidance](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4).
The operator remains responsible for applicable local and equipment-specific
procedures.

* Measure the arm, fixture and payload masses, pivot distances, center of
  mass and payload inertia. Record uncertainties, compliance and play.
  Photograph the mounting orientation without personal or location details.
* Establish the downward mechanical zero with an independent angle reference.
  Measure the difference between motor-side and output-side motion. Record
  quantization, filter type, group delay and any software wrapping.
* Record supply voltage **at the actuator**, signed current, temperature,
  torque-enable state and gain readbacks. Log monotonic host send and receive
  times, bus timestamps, controller sample time and independent encoder time.
  Use a shared trigger or clock calibration to measure skew and drift.
* Before each trial, check first response direction, units, stop behavior
  and stable initial state using a lab-approved low-energy test. Capture
  pre-roll data. Abort on disagreement, unexpected contact, slipping fixtures,
  late or missing telemetry, clock loss or a breached safety limit.

## 3. Separate mechanics, sensing and actuation

Randomize safe trial order within module and temperature blocks. Repeat in
both directions and interleave control recordings to detect changes as
the apparatus warms. Use small reversals, holds, ramps, multi-frequency
commands and permitted coast phases. Keep whole families, payloads and
at least one gain unseen until the fit and uncertainty band are frozen.

| Possible explanation | Intervention | Observable that separates it |
| --- | --- | --- |
| Inertia versus motor lag | Change second moment while matching gravitational moment | Transient shift under known inertia with matched static torque |
| Encoder offset versus static friction | Independent link reference, approach from each direction | Common zero shift versus path-dependent reversal error |
| Delay versus command interpolation | Hardware edge marker, repeat at different logging rates | Stable physical edge lag versus a shift with sampling phase |
| Driver braking versus fixture drag | Record only lab-approved, electrically verified modes | Difference in deceleration with matched load and speed |
| Load friction versus voltage sag | Repeat loads with terminal instrumentation | Residual association with actual voltage or current |

## 4. Score once and archive enough to challenge the conclusion

Keep an untouched copy of the raw clocks and a separate conversion manifest.
Only initial angle, predeclared initial speed, rig and timed inputs may enter
the replay. No hidden resets. Report independent encoder and onboard errors
separately, actual sample loss, drift, errors at several horizons, empirical
coverage and interval width. Include worst-trial traces. Estimate paired
effects across independently collected units and sessions. Report the
number of modules alongside the number of trials. If a mechanistic
explanation fails an intervention, keep the predictive model labeled
effective and describe the competing explanation.

## 5. Additional gate for policy transfer

Only after stand validation and a separate lab safety review, compare frozen
policies trained with identical seeds, task definitions, observations,
normalization, action rates and compute ceilings. Use blinded, randomized
paired trials from measured initial states. Hold out hardware, loads and
task variants. Log task success, tracking, peak loads, energy, saturation,
deadline misses, interventions and failures. A gain counts only under the
predeclared safety and resource limits, with uncertainty across hardware and
independent trials. Release the protocol, deviations, failures and permitted
measurements together. No transfer claim follows from the current release.
