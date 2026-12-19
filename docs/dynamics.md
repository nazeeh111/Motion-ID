# Dynamics and simulation contract

Motion ID identifies an **effective closed-loop servo** for one freely
swinging axis. The model takes a position setpoint and an enable bit, with
known inertia and gravity. It does not estimate winding current, thermal
state, gear tooth contact, contact forces or coupled arm motion.

The equations below are the shared M3 base model. The [0.2 response
and uncertainty specification](v02-method.md) gives the speed-dependent
term, expanded state, and empirical half-width for profiled models.

## One tick

Use SI units. Let `h = 0.005 s`, `q` be angle in rad, `v` angular velocity
in rad/s and `u` the current goal in rad. Let `a` denote arm length, `l`
the distance to the payload center, `m` arm mass, `p` payload mass, and
`Ip` payload inertia about its center.

```text
J = armature + m a²/3 + p l² + Ip
b = -9.80665 (m a/2 + p l) sin(q + zero)
d = delay / h
e = (1 - d) u + d previous_goal - q
active = e - clip(e, -π/1800, π/1800)
duty = clip(active kp 0.001 (180/π) kp_ratio - derivative v, -0.99, 0.99)
motor_on  = stall (duty - emf v)
motor_off = -stall brake_ratio emf v
limit = dry + |load_friction b - motor_friction motor| + viscous |v|
friction = -clip(J v/h + motor + b, -limit, limit)
v_next = v + h (motor + b + friction) / J
q_next = q + h v_next
previous_goal_next = u
tick_next = tick + 1
```

Only the goal uses fractional delay. Enable acts immediately on this grid.
The friction impulse cannot reverse a stopped joint by itself. The
semi-implicit update advances velocity first. A replay of N measurements
has N−1 transitions. Its first prediction is the shared observed angle.
The final input has no subsequent label. A zero order hold for four policy
substeps advances all four ticks, including the history update on tick one.

In the M3 variant, load and motor friction coefficients are equal and
`brake_ratio` is one. These are the equations of the load-dependent BAM
model on this rig. The extended variant fits separate coefficients and an
effective unpowered braking scale. No architecture assumes that any single
fitted constant measures a unique physical property.

## Interchange

Side and knee recordings use version 2 and identify the output in the
rig. Version 1 hip recordings omit that key. A version 2 servo contract
declares its transmission and response function. With a conditional
interval, a version 2 snapshot also stores the two moving averages and
the previous enable flag. The state key covers the live interval function.
The legacy version 1 hip key is unchanged and only binds plant and rig.
For that format, keep the interval file matched separately.

* `motion-id/recording/1` stores SI geometry, gain, source digest, family,
  module, first source time and equal-length arrays of goals, enables and labels.
* `motion-id/servo/1` carries parameter values with unit-bearing keys, the
  fixed contract, calibration membership, source hashes, fit objective and
  seed, empirical limits and a residual interval when calibrated. A model
  fitted without separate calibration has `uncertainty: null`.
  `model.outside_fit(recording)` lists any observed ranges exceeded,
  including duration. It never clips a prediction.
* `motion-id/state/1` stores q, v, previous goal, integer tick, tick duration
  and a key derived from the dynamics and rig. Restoring with a different
  payload, gain, model or time step fails. The key checks compatibility. Publisher authentication is separate. Transfer one JSON object per environment.

```python
import json
from motion_id import example
from motion_id.native import Native
from motion_id.batch import Batch

servo, r = example("knee")
axis = Native(servo, r.rig)
axis.reset(r.position[0], r.command[0])
axis.step(r.command[0], bool(r.enabled[0]))
state = json.loads(json.dumps(axis.snapshot()))

batch = Batch(servo, [r.rig, r.rig])
batch.restore([state, state])
batch.step([0.1, -0.2], [True, True])
before = batch.snapshot()
batch.reset(0., 0., ids=[1])
assert before[0] == batch.snapshot()[0]
axis.restore(batch.snapshot()[0])
print(axis.tick, axis.radius)  # elapsed physics ticks, current half-width in rad
```

Run [the complete example](../examples/state_handoff.py) from a checkout
with the native and learning extras installed.

~~~sh
python examples/state_handoff.py side
~~~

At tick 320 it moves the native state into two tensor environments. It resets
only the second, then resumes the first in MuJoCo at tick 880. It checks the
remaining position and half-width against a continuously running native
instance. The only measured pose used for stepping is the first.

The native adapter creates a hinge with the correct first and second
moments. A small part of rotor inertia is allocated to the body so the
unloaded model remains valid. The Python controller supplies shaft torque.
MuJoCo computes gravity, inertia and integration with `mj_step`. The MJCF
alone has no dynamic controller. Use the adapter together with the JSON.
There are no observation callbacks, network services or language models
in any step path.

The PyTorch backend evaluates vector equations on the input device. Use
`step` for input checks, `step_tensors` for prevalidated tensors with shape
`(N,)` and matching floating dtype and Boolean enables. Its autograd graph
is piecewise differentiable. Friction boundaries and saturation introduce
kinks. Default float64 CPU is the parity reference. The CPU-only
`hold_cpu` accelerator requires `torch.no_grad()`, float64 and a C99 compiler.
Policy gradients can still use sampled action likelihoods. It does not
differentiate through physics. The optional compiler builds the bundled C
source in a temporary directory. No executable material comes from model JSON.

## What a parameter can hide

| Observation | Confounding mechanism | Discriminating measurement |
| --- | --- | --- |
| Delayed motion | Register update timing, sample hold age, bus skew, filtered potentiometer | Synchronized command edge, independent angle sensor and a common trigger |
| High rotor inertia | Payload center error, flex, hidden fixture mass | Measure mass and center directly, add known inertia while matching first moment |
| Breakaway threshold | Encoder quantization, backlash, deadband, bearing stiction | Reversals under several preloads with encoders on both sides |
| Gain or friction changes with load | Voltage drop, loop saturation, heating, incorrect gravity zero | Log terminal voltage, signed current, angle and temperature while interleaving loads |
| Slow coast after disable | Driver braking, bearing damping, fixture drag | Verify electrical mode, instrument coast and driven phases separately |

The observed torque scale can combine resistance and torque constant. Back
EMF and viscous loss can trade off. A better angle fit alone cannot identify
them separately. The empirical band summarizes the calibration distribution.
Its intended use is marginal coverage on similar runs. It provides no pathwise or safety guarantee. Outside
the fit envelope, under contacts, at other firmware settings or other time
steps, recalibrate and validate before interpreting scores.

### Interpreting the release envelope

The 0.2 profiled fits all saw controller gains 40, 80 and 160, command
extrema near ±1.759 rad and an unloaded condition. Their upper limits
differ by output. Values below come from each export. Effective delay
includes sensor, sampling and command alignment effects.

| Output | Max added inertia (kg m²) | Max gravity moment (N m) | Longest fit (s) | Effective delay (ms) |
| --- | ---: | ---: | ---: | ---: |
| [Side](../src/motion_id/assets/side.json) | 0.007714257 | 0.44438 | 5.985 | 3.084 |
| [Knee](../src/motion_id/assets/knee.json) | 0.007716491 | 0.44448 | 5.980 | 3.101 |
| [Hip](../src/motion_id/assets/hip.json) | 0.007168117 | 0.41337 | 5.980 | 2.973 |

Use the matching rig and the documented 5 ms clock. Commands outside
±π, incompatible outputs and unsupported gains fail input validation.
Within those limits the simulator continues through an extrapolation
and reports ranges crossed. A new gain, waveform or temperature can
still lie inside the numeric range check.

The original v0.1 M3 hip fit observed gains 40, 80 and 160, command extrema close
to ±1.76 rad, load inertia from 0 through 0.007168 kg m², gravity amplitude
up to 0.4134 Nm and runs up to 5.98 s. The range check is a bounding box,
so gain 120 is inside that box despite being unseen during fitting. The
gait recordings last longer than the fit runs. The identified 3.095 ms
effective delay is specific to this sampled pipeline. Parameter bounds in
the fitting code define a search region and carry no hardware authorization.
