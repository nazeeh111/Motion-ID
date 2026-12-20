"""Batched ST3025 sampling. Tensors are float64 with one row per environment."""

import math

import numpy as np
import torch

from ..records import DT
from .plant import HISTORY, parse, radius, snapshot

COLS = HISTORY + 4


class Batch:
    def __init__(self, model, rigs, *, device="cpu"):
        self.model, self.rigs = model, tuple(rigs)
        self.n = len(self.rigs)
        if not self.n:
            raise ValueError("Empty batch")
        for rig in self.rigs:
            model.key(rig)
        self.device = torch.device(device)
        self.state = torch.zeros((self.n, COLS), dtype=torch.float64, device=self.device)
        self.tick = torch.zeros(self.n, dtype=torch.int64, device=self.device)
        self._geometry = np.array(
            [(r.inertia, r.gravity, r.kp, r.voltage_v) for r in self.rigs], dtype=np.float64
        )
        self.inertia, self.gravity, self.kp, self.volts = self.tensor(self._geometry).unbind(1)
        self._parameters = model.params.vector()
        self._coeff = model.band.vector() if model.band else np.zeros(9)
        self._conditional = bool(model.band and model.band.method == "conditional")
        self._initial = 0.0 if self._conditional else float(self._coeff[0])
        self.state[:, 11] = self._initial

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float64, device=self.device)

    @property
    def q(self):
        return self.state[:, 0]

    @property
    def v(self):
        return self.state[:, 1]

    @property
    def radius(self):
        return self.state[:, 11] if self.model.band else None

    def indices(self, ids):
        if ids is None:
            return torch.arange(self.n, device=self.device)
        idx = torch.as_tensor(ids, device=self.device)
        if (
            idx.ndim != 1
            or idx.dtype not in (torch.int32, torch.int64)
            or (idx < 0).any()
            or (idx >= self.n).any()
            or idx.unique().numel() != idx.numel()
        ):
            raise ValueError("Invalid environment indices")
        return idx.long()

    def reset(self, q, goal, velocity=0.0, *, ids=None):
        idx = self.indices(ids)
        q, v, u = [self.tensor(x).expand(len(idx)) for x in (q, velocity, goal)]
        if (
            not torch.isfinite(q).all()
            or not torch.isfinite(v).all()
            or not torch.isfinite(u).all()
            or (v.abs() >= 100).any()
            or (u.abs() > math.pi).any()
        ):
            raise ValueError("Invalid starting conditions")
        data = torch.stack(
            [q, v, *([u] * HISTORY), torch.zeros_like(u), torch.full_like(u, self._initial)], 1
        )
        self.state = self.state.index_copy(0, idx, data)
        self.tick = self.tick.index_fill(0, idx, 0)

    def snapshot(self):
        rows = self.state.detach().cpu().tolist()
        return [
            snapshot(self.model, r, d[0], d[1], d[2:10], d[10], k)
            for r, d, k in zip(self.rigs, rows, self.tick.tolist(), strict=True)
        ]

    def restore(self, states, *, ids=None):
        idx = self.indices(ids)
        if len(states) != len(idx):
            raise ValueError("Expected one snapshot for each selected environment")
        rows, ticks = [], []
        for i, x in zip(idx.tolist(), states, strict=True):
            rig = self.rigs[i]
            q, v, g, on, k = parse(self.model, rig, x)
            w = radius(self.model.band, rig, q, v, g[0], on, k)
            rows.append([q, v, *g, float(on), w or 0.0])
            ticks.append(k)
        if rows:
            self.state = self.state.index_copy(0, idx, self.tensor(rows))
            self.tick = self.tick.index_copy(
                0, idx, torch.tensor(ticks, dtype=torch.int64, device=self.device)
            )

    def _controls(self, goal, enabled):
        u = self.tensor(goal)
        on = torch.as_tensor(enabled, device=self.device)
        if (
            u.ndim > 1
            or on.ndim > 1
            or u.numel() not in (1, self.n)
            or on.numel() not in (1, self.n)
            or u.layout != torch.strided
            or on.layout != torch.strided
            or on.dtype != torch.bool
        ):
            raise ValueError("Pass one goal and Boolean enable per environment")
        return u.expand(self.n), on.expand(self.n)

    def step(self, goal, enabled=True):
        u, on = self._controls(goal, enabled)
        if not torch.isfinite(u).all() or (u.abs() > math.pi).any():
            raise ValueError("Expected bounded goals")
        p = self.model.params
        d = p.delay_s / DT
        k = int(d)
        f = d - k
        q, v = self.q, self.v
        delayed = self.state[:, k + 1] if k else u
        if f:
            delayed = (1 - f) * delayed + f * self.state[:, k + 2]
        duty = ((delayed - q) * self.kp * p.kp_nm_per_rad / p.stall_12v_nm).clamp(-1.0, 1.0)
        motor = (p.stall_12v_nm * (self.volts / 12.0) * duty - p.drag_nm_s_rad * v) * on
        if p.torque_limit_nm is not None:
            motor = motor.clamp(-p.torque_limit_nm, p.torque_limit_nm)
        bias = -self.gravity * torch.sin(q + p.zero_rad)
        budget = (
            p.dry_nm + p.load_friction * (motor - bias).abs() + p.viscous_nm_s_rad * v.abs()
        )
        J = self.inertia + p.armature_kg_m2
        net = motor + bias
        friction = (J * v / DT + net).clamp(-budget, budget)
        v = v + DT * (net - friction) / J
        q = q + DT * v
        if not torch.isfinite(q).all() or not (v.abs() < 100).all():
            raise FloatingPointError("Invalid ST3025 step")
        if self._conditional:
            c = self._coeff
            gap = (u - q).abs()
            powered = (
                c[0]
                + c[3] * (v.abs() / 8).clamp(max=2)
                + c[4] * gap
                + c[5] * (0.2 * gap * self.kp - 0.65).clamp(0.0, 1.0)
                + c[6] * torch.sin(q).abs() * self.gravity / (0.5 * self.kp)
            ) * c[7]
            passive = (c[0] + c[1] + c[2] * (20 * self.inertia).clamp(max=1.0)) * c[8]
            width = torch.where(on, powered, passive)
        else:
            width = torch.full_like(q, self._initial)
        self.state = torch.cat(
            (
                torch.stack([q, v, u], 1),
                self.state[:, 2:9],
                torch.stack([on.to(q.dtype), width], 1),
            ),
            1,
        )
        self.tick = self.tick + 1
        return self.q

    def hold_cpu(self, goal, enabled=True, ticks=1):
        """Apply a held action in a fused C99 step, outside autograd."""
        if self.device.type != "cpu" or torch.is_grad_enabled():
            raise RuntimeError("Use CPU tensors under torch.no_grad()")
        if type(ticks) is not int or not 1 <= ticks <= 1_000_000:
            raise ValueError("Invalid hold length")
        from .fit import accelerator

        u, on = self._controls(goal, enabled)
        if (
            self.state.shape != (self.n, COLS)
            or self.state.dtype != torch.float64
            or self.state.layout != torch.strided
            or self.state.device.type != "cpu"
            or self._coeff.shape != (9,)
            or self._parameters.shape != (10,)
            or self._geometry.shape != (self.n, 4)
        ):
            raise ValueError("Invalid state buffer")
        s = self.state.resolve_neg().contiguous()
        u = u.resolve_neg().contiguous()
        on = on.contiguous()
        out = torch.empty((self.n, COLS), dtype=torch.float64, device="cpu")
        ok = accelerator()[1](
            self._parameters,
            self._coeff,
            int(self._conditional),
            self.n,
            ticks,
            self._geometry,
            s.data_ptr(),
            u.data_ptr(),
            on.data_ptr(),
            out.data_ptr(),
        )
        if not ok:
            raise ValueError("Invalid goal or unstable trajectory")
        self.state = out
        self.tick = self.tick + ticks
        return self.q


@torch.no_grad()
def batch_replay(model, r):
    b = Batch(model, [r.rig])
    b.reset(r.position[0], r.command[0])
    q = [b.q.item()]
    for u, on in zip(r.command[:-1], r.enabled[:-1], strict=True):
        q.append(b.step(u, bool(on)).item())
    return np.array(q)
