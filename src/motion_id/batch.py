"""PyTorch training backend. No simulator callbacks or per-step observation input."""

import math

import torch

from .model import CAP, DEAD, DUTY_PER_DEG, State, pack_state, unpack_state
from .records import DT


class Batch:
    def __init__(self, model, rigs, *, device="cpu", dtype=torch.float64):
        self.model = model
        self.rigs = tuple(rigs)
        if not self.rigs or dtype not in (torch.float32, torch.float64):
            raise ValueError("Expected a non-empty float32 or float64 batch")
        self.dtype = dtype
        self.device = torch.device(device)
        self.n = len(self.rigs)
        self.q = torch.zeros(self.n, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.q)
        self.previous = torch.zeros_like(self.q)
        self.tick = torch.zeros(self.n, dtype=torch.int64, device=device)
        p = model.params
        self.gravity = self._tensor([r.gravity for r in self.rigs])
        self.inertia = self._tensor([r.inertia + p.armature_kg_m2 for r in self.rigs])
        self.gain = self._tensor(
            [r.kp * DUTY_PER_DEG * (180 / math.pi) * p.kp_ratio for r in self.rigs]
        )

    def _tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=self.dtype)

    def _ids(self, ids):
        if ids is None:
            return torch.arange(self.n, device=self.device)
        ids = torch.as_tensor(ids, device=self.device)
        if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Pass a vector of integer environment indices")
        if (
            torch.any(ids < 0)
            or torch.any(ids >= self.n)
            or torch.unique(ids).numel() != ids.numel()
        ):
            raise ValueError("Duplicate or invalid reset indices")
        return ids.long()

    def reset(self, q, goal, velocity=0.0, *, ids=None):
        idx = self._ids(ids)
        values = [self._tensor(v).expand(len(idx)) for v in (q, velocity, goal)]
        if (
            any(not torch.isfinite(v).all() for v in values)
            or (values[2].abs() > math.pi).any()
        ):
            raise ValueError("Invalid reset state")
        self.q, self.v, self.previous = [
            old.index_copy(0, idx, value)
            for old, value in zip((self.q, self.v, self.previous), values, strict=True)
        ]
        self.tick = self.tick.index_fill(0, idx, 0)

    def snapshot(self):
        def portable(goal):
            # The rounded float32 encoding of pi is just outside the float64 interval.
            if self.dtype == torch.float32 and abs(goal) == 3.1415927410125732:
                return math.copysign(math.pi, goal)
            return goal

        rows = zip(
            *(a.detach().cpu().tolist() for a in (self.q, self.v, self.previous, self.tick)),
            strict=True,
        )
        return [
            pack_state(
                self.model,
                rig,
                State(row[0], row[1], portable(row[2]), row[3]),
            )
            for rig, row in zip(self.rigs, rows, strict=True)
        ]

    def restore(self, snapshots, *, ids=None):
        idx = self._ids(ids)
        if len(idx) != len(snapshots):
            raise ValueError("Expected one snapshot per selected environment")
        states = [
            unpack_state(self.model, self.rigs[i], s)
            for i, s in zip(idx.tolist(), snapshots, strict=True)
        ]
        self.reset(
            [s.q_rad for s in states],
            [s.previous_goal_rad for s in states],
            [s.v_rad_s for s in states],
            ids=idx,
        )
        ticks = torch.tensor([s.tick for s in states], dtype=torch.int64, device=self.device)
        self.tick = self.tick.index_copy(0, idx, ticks)

    def hold_cpu(self, goal, enabled=True, ticks=1):
        """Fuse an action hold for CPU sampling under torch.no_grad().

        Requires float64, an explicit positive number of ticks and a C99
        compiler. The policy still trains in torch. For gradients through the
        dynamics use step_tensors instead.
        """
        from dataclasses import asdict

        import numpy as np

        from .fit import _accelerator

        if self.device.type != "cpu" or self.dtype != torch.float64 or torch.is_grad_enabled():
            raise RuntimeError("Use float64 CPU tensors and torch.no_grad() for hold_cpu")
        if type(ticks) is not int or not 1 <= ticks <= 1_000_000:
            raise ValueError("Invalid tick count")
        if not hasattr(self, "_fused"):
            self._fused = _accelerator()[2]
            self._parameters = np.array(
                list(asdict(self.model.params).values()), dtype=np.float64
            )
            self._rig_data = np.array(
                [[getattr(r, key) for r in self.rigs] for key in ("kp", "inertia", "gravity")],
                dtype=np.float64,
            ).ravel()
        u = self._tensor(goal).expand(self.n).contiguous()
        on = torch.as_tensor(enabled, device=self.device).expand(self.n)
        if on.dtype != torch.bool or not torch.isfinite(u).all() or (u.abs() > math.pi).any():
            raise ValueError("Expected bounded radian goals and boolean flags")
        q = self.q.detach().contiguous().clone()
        v = self.v.detach().contiguous().clone()
        previous = self.previous.detach().contiguous()
        if (
            any(a.shape != (self.n,) for a in (q, v, previous))
            or self._rig_data.size != 3 * self.n
            or self._parameters.size != 12
        ):
            raise ValueError("Inconsistent batch dimensions")
        self._fused(
            self._parameters,
            self._rig_data,
            self.n,
            ticks,
            previous.numpy(),
            u.detach().numpy(),
            on.double().contiguous().numpy(),
            q.numpy(),
            v.numpy(),
        )
        self.q, self.v, self.previous = q, v, u.detach().clone()
        self.tick = self.tick + ticks
        return self.q

    def step(self, goal, enabled=True):
        goal = self._tensor(goal).expand(self.n)
        enabled = torch.as_tensor(enabled, device=self.device).expand(self.n)
        if enabled.dtype != torch.bool:
            raise ValueError("Expected boolean enable flags")
        if not torch.isfinite(goal).all() or (goal.abs() > math.pi).any():
            raise ValueError("Expected radian goals within ±pi")
        return self.step_tensors(goal, enabled)

    def step_tensors(self, goal, enabled):
        """Hot loop. Caller supplies bounded (N,) floating goals and boolean enables."""
        p = self.model.params
        q, v = self.q, self.v
        frac = p.delay_s / DT
        error = (1 - frac) * goal + frac * self.previous - q
        active = error - error.clamp(-DEAD, DEAD)
        duty = (active * self.gain - p.derivative_s_rad * v).clamp(-CAP, CAP)
        motor = p.stall_nm * torch.where(
            enabled, duty - p.emf_s_rad * v, -p.brake_ratio * p.emf_s_rad * v
        )
        bias = -self.gravity * torch.sin(q + p.zero_rad)
        budget = (
            p.dry_nm
            + (p.load_friction * bias - p.motor_friction * motor).abs()
            + p.viscous_nm_s_rad * v.abs()
        )
        stop = (self.inertia * v) / DT + motor + bias
        net = motor - torch.clamp(stop, -budget, budget) + bias
        self.v = v + DT * net / self.inertia
        self.q = q + DT * self.v
        self.previous = goal.clone()
        self.tick = self.tick + 1
        return self.q


@torch.no_grad()
def rollout_batch(model, rig, initial_rad, commands, enabled):
    b = Batch(model, [rig])
    b.reset(initial_rad, commands[0])
    goals = torch.tensor(commands, dtype=b.dtype)
    on = torch.tensor(enabled, dtype=torch.bool)
    out = [b.q]
    for i in range(len(commands) - 1):
        out.append(b.step_tensors(goals[i : i + 1], on[i : i + 1]))
    return torch.cat(out).numpy()
