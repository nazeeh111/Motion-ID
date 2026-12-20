"""Resume a MuJoCo servo in a tensor batch and return to MuJoCo mid-sweep."""

import argparse
import json

import numpy as np
import torch


@torch.no_grad()
def run(axis):
    if axis == "st3025":
        from motion_id.st3025 import example as waveshare_example
        from motion_id.st3025.batch import Batch
        from motion_id.st3025.native import Native

        servo, recording = waveshare_example()
    else:
        from motion_id.batch import Batch
        from motion_id.native import Native
        from motion_id.release import example

        servo, recording = example(axis)
    goals, enabled = recording.command, recording.enabled
    # Only the first position initializes the physical state.
    native = Native(servo, recording.rig)
    native.reset(recording.position[0], goals[0])
    for k in range(320):
        native.step(goals[k], bool(enabled[k]))

    checkpoint = json.loads(json.dumps(native.snapshot()))
    batch = Batch(servo, [recording.rig] * 2)
    batch.restore([checkpoint, checkpoint])
    before = batch.snapshot()[0]
    batch.reset(0.0, 0.0, ids=[1])
    if batch.snapshot()[0] != before:
        raise AssertionError("Reset affected an unrelated episode")

    # The independent native trajectory is never corrected.
    errors = []
    for k in range(320, 880):
        expected = native.step(goals[k], bool(enabled[k]))
        batch.step([goals[k], 0.0], [bool(enabled[k]), False])
        errors.append([batch.q[0].item() - expected, batch.radius[0].item() - native.radius])

    resumed = Native(servo, recording.rig)
    resumed.restore(json.loads(json.dumps(batch.snapshot()[0])))
    if resumed.tick != 880 or batch.tick.tolist() != [880, 560]:
        raise AssertionError("Lost tick history")
    for k in range(880, len(recording) - 1):
        expected = native.step(goals[k], bool(enabled[k]))
        actual = resumed.step(goals[k], bool(enabled[k]))
        errors.append([actual - expected, resumed.radius - native.radius])
    peak = np.max(np.abs(errors), axis=0)
    if not np.isfinite(peak).all() or max(peak) > 1e-9:
        raise AssertionError("State transfer diverged")
    return dict(
        output=axis,
        ticks=resumed.tick,
        max_angle_difference_rad=peak[0].item(),
        max_radius_difference_rad=peak[1].item(),
        absolute_endpoint_error_rad=float(abs(resumed.d.qpos[0] - recording.position[-1])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "axis", choices=["side", "knee", "hip", "st3025"], nargs="?", default="side"
    )
    print(json.dumps(run(parser.parse_args().axis), indent=2))
