"""PyTorch training backend. No simulator callbacks or per-step observation input."""

import math

import torch

from . import intervals
from .model import CAP, DEAD, DUTY_PER_DEG, State, pack_state, unpack_state
from .records import DT


class Batch:
    def __init__(self, model, rigs, *, device="cpu", dtype=torch.float64):
        self.model = model
        self.rigs = tuple(rigs)
        for rig in self.rigs:
            model.check_rig(rig)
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

        if model.response:
            self.rise, self.drag = self._tensor(
                [model.response.factors(r.kp) for r in self.rigs]
            ).unbind(dim=1)

        self._coeff = None
        self._radius = None
        self._history = torch.zeros((3, self.n), dtype=dtype, device=device)
        if model.adaptive:
            self._coeff = self._tensor(
                [intervals.coefficients(model.uncertainty, r) for r in self.rigs]
            ).T.contiguous()
            self._proxy = self._tensor([r.kp * intervals.DUTY_GAIN for r in self.rigs])
            self._radius = torch.zeros_like(self.q)
        elif model.uncertainty:
            self._radius = torch.full_like(self.q, model.uncertainty["radius_rad"])

    @property
    def radius(self):
        """Half-width in radians per environment, or None without calibration."""
        return self._radius

    def _width(self):
        c = self._coeff
        a, demand, on = self._history
        gap = (self.previous - self.q).abs()
        value = (
            c[0]
            + c[1] * (self.v.abs() / 8).clamp(max=2.0)
            + c[2] * (4 * gap).clamp(max=1.0)
            + c[3] * (gap * self._proxy - 0.6).clamp(0.0, 1.0)
            + c[4] * a
            + c[5] * demand
        )
        return torch.where(self.tick == 0, 0.0, torch.where(on.bool(), value, c[6]))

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
        if self._coeff is not None:
            self._history = self._history.index_fill(1, idx, 0.0)
            self._radius = self._radius.index_fill(0, idx, 0.0)

    def snapshot(self):
        def portable(goal):
            # The rounded float32 encoding of pi is just outside the float64 interval.
            if self.dtype == torch.float32 and abs(goal) == 3.1415927410125732:
                return math.copysign(math.pi, goal)
            return goal

        history = self._history.T.detach().cpu().tolist()
        rows = zip(
            *(a.detach().cpu().tolist() for a in (self.q, self.v, self.previous, self.tick)),
            strict=True,
        )
        return [
            pack_state(
                self.model,
                rig,
                State(row[0], row[1], portable(row[2]), row[3]),
                memory,
            )
            for rig, row, memory in zip(self.rigs, rows, history, strict=True)
        ]

    def restore(self, snapshots, *, ids=None):
        idx = self._ids(ids)
        if len(idx) != len(snapshots):
            raise ValueError("Expected one snapshot per selected environment")
        parsed = [
            unpack_state(self.model, self.rigs[i], s)
            for i, s in zip(idx.tolist(), snapshots, strict=True)
        ]
        if not parsed:
            return
        states, memory = zip(*parsed, strict=True)
        self.reset(
            [s.q_rad for s in states],
            [s.previous_goal_rad for s in states],
            [s.v_rad_s for s in states],
            ids=idx,
        )
        ticks = torch.tensor([s.tick for s in states], dtype=torch.int64, device=self.device)
        self.tick = self.tick.index_copy(0, idx, ticks)
        if self._coeff is not None:
            self._history = self._history.index_copy(1, idx, self._tensor(memory).T)
            new = self._width()
            self._radius = self._radius.index_copy(0, idx, new.index_select(0, idx))

    def hold_cpu(self, goal, enabled=True, ticks=1):
        """Fuse an action hold for CPU sampling under torch.no_grad().

        Requires float64, an explicit positive number of ticks and a C99
        compiler. The policy still trains in torch. For gradients through the
        dynamics use step_tensors instead.
        """
        if self.device.type != "cpu" or self.dtype != torch.float64 or torch.is_grad_enabled():
            raise RuntimeError("Use float64 CPU tensors and torch.no_grad() for hold_cpu")
        if type(ticks) is not int or not 1 <= ticks <= 1_000_000:
            raise ValueError("Invalid tick count")
        if not hasattr(self, "_fused"):
            import numpy as np

            from .fit import _accelerator, _pack_params

            self._fused = _accelerator()[2]
            self._parameters = _pack_params(self.model.params, self.model.response)
            setup = np.zeros((10, self.n), dtype=np.float64)
            setup[:3] = [
                [getattr(r, k) for r in self.rigs] for k in ("kp", "inertia", "gravity")
            ]
            if self._coeff is not None:
                setup[3:] = self._coeff.numpy()
            self._rig_data = setup.ravel()
        n = self.n
        u = self._tensor(goal)
        on = torch.as_tensor(enabled, device=self.device)
        if u.shape != (n,):
            u = u.expand(n)
        if on.shape != (n,):
            on = on.expand(n)
        if on.dtype != torch.bool or on.layout != torch.strided:
            raise ValueError("Expected boolean flags")
        adaptive = self._coeff is not None
        # All tensors below own or reference live storage through the call.
        # The output never aliases inputs, earlier tensors or caller storage.
        q, v, prev, hist = self.q, self.v, self.previous, self._history
        if (
            any(
                a.shape != (n,)
                or a.dtype != torch.float64
                or a.device.type != "cpu"
                or a.layout != torch.strided
                for a in (q, v, prev, u)
            )
            or hist.shape != (3, n)
            or hist.dtype != torch.float64
            or hist.device.type != "cpu"
            or hist.layout != torch.strided
            or self._rig_data.size != 10 * n
            or self._parameters.size != 14
            or on.device.type != "cpu"
        ):
            raise ValueError("Inconsistent batch dimensions or device")
        q = q.resolve_neg().contiguous()
        v = v.resolve_neg().contiguous()
        prev = prev.resolve_neg().contiguous()
        hist = hist.resolve_neg().contiguous()
        u = u.resolve_neg().contiguous()
        on = on.contiguous()
        out = torch.empty((7 if adaptive else 3, n), dtype=torch.float64, device="cpu")
        success = self._fused(
            self._parameters.ctypes.data,
            self._rig_data.ctypes.data,
            n,
            ticks,
            q.data_ptr(),
            v.data_ptr(),
            prev.data_ptr(),
            u.data_ptr(),
            on.data_ptr(),
            hist.data_ptr(),
            out.data_ptr(),
            int(adaptive),
        )
        if not success:
            raise ValueError("Non-finite state or goal outside ±pi")
        self.q, self.v, self.previous = out[0], out[1], out[2]
        if adaptive:
            self._history, self._radius = out[3:6], out[6]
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
        limit, drag = CAP, p.emf_s_rad
        if self.model.response:
            ramp = ((v.abs() - 3.0) / 5.0).clamp(0.0, 1.0)
            limit = CAP * (1.0 + self.rise * ramp)
            drag = p.emf_s_rad * (1.0 + self.drag * ramp)
        effort = (active * self.gain - p.derivative_s_rad * v).clamp(-limit, limit)
        motor = p.stall_nm * torch.where(
            enabled, effort - drag * v, -p.brake_ratio * p.emf_s_rad * v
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
        if self._coeff is not None:
            activity, demand, _ = self._history
            proxy = (goal - self.q).abs() * self._proxy * enabled
            self._history = torch.stack(
                (
                    0.95 * activity + 0.05 * ((self.v - v).abs() / 1.5).clamp(max=1.5),
                    0.95 * demand + 0.05 * proxy.clamp(max=1.5),
                    enabled.to(self.dtype),
                )
            )
            self._radius = self._width()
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
