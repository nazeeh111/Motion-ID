"""Explicit adapter to upstream BAM. Measurements after t0 never enter its log."""

from __future__ import annotations

import numpy as np
from bam.mangdang.pendulum import fold
from bam.model import load_model, load_model_from_dict
from bam.simulate import Simulator

from motion_id import DT, replay
from motion_id.records import OUTPUTS

MOTOR = "mangdang_md300_id_2"


def convert(p, motor=MOTOR):
    """Map identified effective torque constants into one equivalent BAM pair."""
    if p.brake_ratio != 1.0 or p.motor_friction != p.load_friction:
        raise ValueError("Expected the symmetric M3 submodel")
    resistance = np.clip(12 * 0.68 / p.stall_nm, 8, 24)
    return {
        "model": "m3",
        "actuator": motor,
        "kt": float(p.stall_nm * resistance / 12),
        "R": float(resistance),
        "kt_emf": 12 * p.emf_s_rad,
        "armature": p.armature_kg_m2,
        "error_gain_ratio": p.kp_ratio,
        "kd_ratio": p.derivative_s_rad / (400 * 2.87e-5),
        "command_delay": p.delay_s,
        "q_offset": p.zero_rad,
        "friction_base": p.dry_nm,
        "friction_viscous": p.viscous_nm_s_rad,
        "load_friction_base": p.motor_friction,
    }


def make_log(records):
    """BAM's vectorized log format with padding *after* each last sample."""
    n = max(map(len, records))
    setups = []
    for r in records:
        rig = r.rig
        if rig.inertia:
            setups.append(fold(vars(rig)))
        else:
            setups.append(dict(length=0.0, arm_mass=0.0, mass=0.0))
    log = {k: np.array([a[k] for a in setups]) for k in ("mass", "arm_mass", "length")}
    cmd = np.stack([np.pad(r.command, (0, n - len(r)), mode="edge") for r in records], axis=1)
    enabled = np.stack(
        [np.pad(r.enabled, (0, n - len(r)), mode="edge") for r in records], axis=1
    )
    entries = [
        {"goal_position": u, "torque_enable": flag}
        for u, flag in zip(cmd, enabled, strict=True)
    ]
    entries[0].update(
        position=np.array([r.position[0] for r in records]), speed=np.zeros(len(records))
    )
    log.update(
        dt=DT,
        kp=np.array([r.rig.kp for r in records]),
        vin=12.0,
        cur_cap_ma=1500,
        at32_pwm_scale=0.001,
        at32_max_pwm_duty_cycle=0.99,
        at32_kd_position=400.0,
        entries=entries,
    )
    return log


def predict(records, *, refit=None, prior=None):
    if (refit is None) == (prior is None):
        raise ValueError("Use either training-only parameters or external weights")
    axis = records[0].rig.output
    if any(r.rig.output != axis for r in records):
        raise ValueError("BAM needs one transmission per batch")
    motor = f"mangdang_md300_id_{OUTPUTS.index(axis) + 1}"
    upstream = (
        load_model_from_dict(convert(refit.params, motor))
        if refit
        else load_model(motor_name=motor, model=prior)
    )
    positions, velocities, _ = Simulator(upstream).rollout_log(
        make_log(records), reset_period=None, simulate_control=True
    )
    if np.max(np.abs(velocities)) >= 100.0:
        raise FloatingPointError("BAM reached its velocity clamp")
    q = np.asarray(positions)
    result = [q[: len(r), i] for i, r in enumerate(records)]
    if refit:
        for r, y in zip(records, result, strict=True):
            np.testing.assert_allclose(y, replay(refit, r), rtol=0, atol=1e-9)
    return result
