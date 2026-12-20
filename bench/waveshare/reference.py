"""Cross-check the fitted M3 against upstream BAM with periodic resets disabled."""

import numpy as np

from motion_id import DT


def convert(p):
    if p.torque_limit_nm is not None:
        raise ValueError("Use only the M3 submodel")
    kt = 12 * p.drag_nm_s_rad / p.stall_12v_nm
    return dict(
        model="m3",
        actuator="waveshare_st3025",
        kt=kt,
        R=12 * kt / p.stall_12v_nm,
        error_gain_ratio=p.kp_nm_per_rad / (p.stall_12v_nm * 0.166),
        armature=p.armature_kg_m2,
        friction_base=p.dry_nm,
        friction_viscous=p.viscous_nm_s_rad,
        load_friction_base=p.load_friction,
        q_offset=p.zero_rad,
        command_delay=p.delay_s,
    )


def upstream(model, runs):
    from bam.model import load_model_from_dict
    from bam.simulate import Simulator

    n = max(map(len, runs))

    def column(name):
        return np.asarray([getattr(r.rig, name) for r in runs])

    def stack(name):
        return np.stack(
            [np.pad(getattr(r, name), (0, n - len(r)), mode="edge") for r in runs], axis=1
        )

    entries = [
        dict(goal_position=u, torque_enable=on)
        for u, on in zip(stack("command"), stack("enabled"), strict=True)
    ]
    entries[0].update(
        position=np.asarray([r.position[0] for r in runs]), speed=np.zeros(len(runs))
    )
    log = dict(
        dt=DT,
        vin=column("voltage_v"),
        kp=column("kp"),
        mass=column("payload_mass"),
        arm_mass=column("arm_mass"),
        length=column("arm_length"),
        entries=entries,
    )
    x = load_model_from_dict(convert(model.params))
    y, v, _ = Simulator(x).rollout_log(log, simulate_control=True, reset_period=None)
    if not np.max(np.abs(v)) < 100:
        raise ValueError("Upstream velocity limiter reached")
    return [np.asarray(y)[: len(r), j] for j, r in enumerate(runs)]
