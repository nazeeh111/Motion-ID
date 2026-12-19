"""Supervised nonlinear state-space baseline with a fixed causal filter bank.

No lagged measured labels or fitted simulator features. At each time k the
network predicts the deviation from a low-pass command, given history through
k-1. Its filter state can be stepped online during policy training.
"""

import math
import time

import numpy as np
import torch
from scipy.signal import lfilter

from motion_id import DT

TAU = (0.005, 0.010, 0.020, 0.040, 0.080, 0.160, 0.320, 0.640, 1.28)
BASE = 3
ALPHA = np.exp(-DT / np.array(TAU))
WIDTH = 48
EPOCHS = 160
BATCH = 4096


def features(r):
    u = r.command[:-1]
    on = r.enabled[:-1].astype(float)
    initial = float(r.position[0])
    x = u * on
    # z[k] = alpha*z[k-1] + (1-alpha)*x[k-1] on the measurement clock.
    traces = np.column_stack(
        [lfilter([1 - a], [1.0, -a], x, zi=[a * initial])[0] for a in ALPHA]
    )
    base = traces[:, BASE]
    t = np.arange(1, len(r)) * DT
    gain, inertia, gravity = r.rig.kp / 100, r.rig.inertia * 250, r.rig.gravity * 4
    feats = np.column_stack(
        [
            base,
            u,
            on,
            x,
            np.full_like(x, gain),
            np.full_like(x, inertia),
            np.full_like(x, gravity),
            np.sin(base) * gravity,
            np.exp(-t / 0.1),
            initial * np.exp(-t / 0.1),
            5 * (x - base),
            (traces - base[:, None]) * 5,
        ]
    )
    return feats, base


def net():
    return torch.nn.Sequential(
        torch.nn.Linear(len(ALPHA) + 11, WIDTH),
        torch.nn.SiLU(),
        torch.nn.Linear(WIDTH, WIDTH),
        torch.nn.SiLU(),
        torch.nn.Linear(WIDTH, 1),
    )


def train_network(runs, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    network = net()
    xs, ys, weights = [], [], []
    for r in runs:
        feat, base = features(r)
        xs.append(feat)
        ys.append((r.position[1:] - base) * 10)
        weights.append(np.full(len(base), 1.0 / len(base)))
    x = torch.tensor(np.vstack(xs), dtype=torch.float32)
    y = torch.tensor(np.concatenate(ys), dtype=torch.float32)
    w = torch.tensor(np.concatenate(weights), dtype=torch.float32)
    w /= w.mean()
    opt = torch.optim.AdamW(network.parameters(), lr=0.003, weight_decay=1e-4)
    initial_clock = time.process_time()
    for epoch in range(epochs):
        for g in opt.param_groups:
            g["lr"] = 0.0001 + 0.0029 * (1 + math.cos(math.pi * epoch / epochs)) / 2
        for idx in torch.randperm(len(y)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            err = network(x[idx]).flatten() - y[idx]
            loss = (torch.sqrt(err.square() + 0.01**2) * w[idx]).mean()
            loss.backward()
            opt.step()
        if (epoch + 1) % 40 == 0:
            print(
                f"MLP epoch {epoch + 1} CPU {time.process_time() - initial_clock:.2f}s",
                flush=True,
            )
    with torch.no_grad():
        score = (((network(x).flatten() - y).abs() * w).mean() / 10).item()
    return dict(
        schema="motion-id/history-mlp/1",
        passes=epochs,
        fit_mae_rad=score,
        weights={k: t.tolist() for k, t in network.state_dict().items()},
    )


def restore(artifact):
    if artifact["schema"] != "motion-id/history-mlp/1":
        raise ValueError("Unknown architecture")
    model = net()
    model.load_state_dict({k: torch.tensor(v) for k, v in artifact["weights"].items()})
    return model.eval()


@torch.no_grad()
def predict(model, r):
    feat, base = features(r)
    y = base + model(torch.tensor(feat, dtype=torch.float32)).flatten().numpy() / 10
    return np.r_[r.position[0], y]


class HistoryBatch:
    def __init__(self, model, rigs):
        self.model = model
        self.rigs = rigs
        self.alpha = torch.tensor(ALPHA, dtype=torch.float32)
        self.gain = torch.tensor([r.kp / 100 for r in rigs])
        self.gravity = torch.tensor([r.gravity * 4 for r in rigs])
        self.inertia = torch.tensor([r.inertia * 250 for r in rigs])
        self.reset(torch.zeros(len(rigs)))

    def reset(self, q):
        self.initial = q.clone()
        self.decay = torch.ones_like(q)
        self.q = q.clone()
        self.v = torch.zeros_like(q)
        self.z = q[:, None].repeat(1, len(ALPHA))

    def step_tensors(self, u, on):
        x = on * u
        self.z = self.alpha * self.z + (1 - self.alpha) * x[:, None]
        base = self.z[:, BASE]
        self.decay *= math.exp(-DT / 0.1)
        feats = torch.cat(
            [
                torch.stack(
                    [
                        base,
                        u,
                        on.float(),
                        x,
                        self.gain,
                        self.inertia,
                        self.gravity,
                        torch.sin(base) * self.gravity,
                        self.decay,
                        self.initial * self.decay,
                        5 * (x - base),
                    ],
                    1,
                ),
                5 * (self.z - base[:, None]),
            ],
            dim=1,
        )
        q = base + self.model(feats).flatten() / 10
        self.v = (q - self.q) / DT
        self.q = q
        return q
