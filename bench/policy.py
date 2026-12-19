"""End-to-end CPU policy training. Run each method in a separate process."""

import argparse
import math
import statistics

import numpy as np
import torch
from torch import nn

from motion_id import DT, Model
from motion_id.batch import Batch

from .common import MODELS, RESULTS, SEED, Measure, dump, load, peak_mib, platform_info, read

N, H, HOLD = 128, 40, 4
BLOCKS, UPDATES, WARMUP = 5, 4, 2
METHODS = (
    "bam-m3",
    "bam-fused",
    "bam-upstream",
    "motion",
    "motion-fused",
    "nominal",
    "sysid",
    "learned",
)


class NativePD:
    def __init__(self, runs, params):
        from .mujoco_id import PositionServo

        self.servos = [PositionServo(r) for r in runs]
        for s in self.servos:
            s.configure(params)
            s.gains(params, True)
        self.lag = params[-1]

    def reset(self, q, u):
        import mujoco as mj

        for s, pos in zip(self.servos, q.tolist(), strict=True):
            mj.mj_resetData(s.m, s.d)
            s.d.qpos[0] = pos
        self.q = q.clone()
        self.v = torch.zeros_like(q)
        self.previous = u.clone()

    def advance(self, u):
        import mujoco as mj

        first = ((1 - self.lag) * u + self.lag * self.previous).tolist()
        q, v = [], []
        for s, delayed, now in zip(self.servos, first, u.tolist(), strict=True):
            s.d.ctrl[0] = delayed
            mj.mj_step(s.m, s.d)
            s.d.ctrl[0] = now
            mj.mj_step(s.m, s.d, nstep=HOLD - 1)
            q.append(s.d.qpos[0])
            v.append(s.d.qvel[0])
        self.q, self.v = torch.tensor(q, dtype=u.dtype), torch.tensor(v, dtype=u.dtype)
        self.previous = u


class Upstream:
    def __init__(self, runs, p):
        from bam.model import load_model_from_dict
        from bam.simulate import Simulator

        from .bam_reference import convert, make_log

        self.sim = Simulator(load_model_from_dict(convert(p)))
        self.servo = self.sim.model.actuator
        self.servo.load_log(make_log(runs))
        self.lag = p.delay_s / DT
        self.on = np.ones(len(runs), dtype=bool)

    def reset(self, q, u):
        self.sim.reset(q.numpy(), np.zeros(len(q)))
        self.previous = u.numpy().copy()
        self.q = q.clone()
        self.v = torch.zeros_like(q)

    def advance(self, u):
        u = u.numpy()
        for _ in range(HOLD):
            target = self.lag * self.previous + (1 - self.lag) * u
            ctrl = self.servo.compute_control(target, self.sim.q, self.sim.dq, DT)
            self.sim.step(ctrl, self.on, DT)
            self.previous = u
        self.q = torch.from_numpy(self.sim.q)
        self.v = torch.from_numpy(self.sim.dq)


def environment(method, runs):
    rigs = [r.rig for r in runs]
    if method in ("sysid", "nominal"):
        from .mujoco_id import NOMINAL

        params = NOMINAL if method == "nominal" else read(MODELS / "sysid.json")["params"]
        env = NativePD(runs, params)
        return env, env.reset, env.advance
    if method == "learned":
        from .learned import HistoryBatch, restore

        env = HistoryBatch(restore(read(MODELS / "learned.json")), rigs)
        flags = torch.ones(len(runs), dtype=torch.bool)

        def reset(q, _):
            env.reset(q.float())

        def advance(goal):
            goal = goal.float()
            for _ in range(HOLD):
                env.step_tensors(goal, flags)

        return env, reset, advance
    if method == "bam-upstream":
        env = Upstream(runs, Model.load(MODELS / "bam-m3.json").params)
        return env, env.reset, env.advance
    path = "bam-m3" if method.startswith("bam") else "motion"
    env = Batch(Model.load(MODELS / f"{path}.json"), rigs)
    flags = torch.ones(len(runs), dtype=torch.bool)

    def advance(goal):
        if method.endswith("-fused"):
            env.hold_cpu(goal, flags, HOLD)
        else:
            for _ in range(HOLD):
                env.step_tensors(goal, flags)

    return env, env.reset, advance


def experiment(method):
    train = load("fit")
    runs = [train[i % len(train)] for i in range(N)]
    return training_loop(runs, *environment(method, runs))


def training_loop(runs, env, reset, advance):
    """One stochastic actor-critic update shared by both release studies."""
    initial = torch.tensor([float(r.position[0]) for r in runs], dtype=torch.float64)
    first = torch.tensor([float(r.command[0]) for r in runs], dtype=torch.float64)
    # References are commanded positions from calibration runs. Each policy
    # episode starts at the bench's first pose and tracks a moving reference.
    goalbank = torch.tensor(np.stack([r.command[:1000] for r in runs]), dtype=torch.float64)
    torch.manual_seed(SEED)
    actor = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2)).double()
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.002)
    noise_sd = 0.08

    def update(index):
        reset(initial, first)
        history, rewards, actions = [], [], []
        with torch.no_grad():
            offset = (index * 37) % (1000 - H * HOLD)
            for k in range(H):
                target = goalbank[:, offset + k * HOLD]
                obs = torch.stack(
                    (env.q.double(), env.v.double() * 0.1, target, (target - env.q).double()),
                    dim=1,
                )
                location = target + 0.25 * actor(obs)[:, 0]
                raw = location + torch.randn(N, dtype=torch.float64) * noise_sd
                # Keep the unbounded Gaussian action for its likelihood.
                advance(raw.clamp(-1.7, 1.7))
                reward = -(target - env.q).square() - 1e-4 * env.v.square()
                history.append(obs)
                actions.append(raw)
                rewards.append(reward)
        future = torch.zeros(N, dtype=torch.float64)
        returns = []
        for reward in reversed(rewards):
            future = reward + 0.97 * future
            returns.append(future)
        target_return = torch.cat(list(reversed(returns)))
        x = torch.cat(history)
        out = actor(x)
        value = out[:, 1]
        advantage = target_return - value.detach()
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        mean = x[:, 2] + 0.25 * out[:, 0]
        nll = 0.5 * ((torch.cat(actions) - mean) / noise_sd).square()
        loss = (nll * advantage).mean() + 0.25 * (value - target_return).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite policy training loss")
        return [loss.item(), torch.stack(rewards).mean().item()]

    return update, actor


def benchmark(method):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    update, actor = experiment(method)
    for i in range(WARMUP):
        update(i)
    before = torch.cat([p.detach().flatten() for p in actor.parameters()])
    blocks = []
    samples = N * H * UPDATES
    for b in range(BLOCKS):
        with Measure() as meter:
            trace = [update(WARMUP + b * UPDATES + i) for i in range(UPDATES)]
        stats = meter.stats
        stats.update(
            policy_samples_s=samples / stats["wall_s"],
            ticks_s=HOLD * samples / stats["wall_s"],
            samples_cpu_s=samples / stats["cpu_s"],
            trace=trace,
        )
        blocks.append(stats)
        print(
            method,
            b,
            round(stats["policy_samples_s"]),
            round(stats["samples_cpu_s"]),
            flush=True,
        )
    delta = (
        (torch.cat([p.detach().flatten() for p in actor.parameters()]) - before).norm().item()
    )
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("No policy update")
    return dict(
        host=platform_info(),
        torch=torch.__version__,
        method=method,
        parallel_envs=N,
        steps_per_update=H,
        physics_ticks_per_action=HOLD,
        warmup_updates=WARMUP,
        measured_updates=BLOCKS * UPDATES,
        policy_samples=BLOCKS * samples,
        parameter_change_l2=delta,
        blocks=blocks,
        peak_rss_mib=peak_mib(),
        seed=SEED,
        median_samples_s=statistics.median(b["policy_samples_s"] for b in blocks),
        median_ticks_s=statistics.median(b["ticks_s"] for b in blocks),
        median_samples_cpu_s=statistics.median(b["samples_cpu_s"] for b in blocks),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    method = parser.parse_args().method
    result = benchmark(method)
    dump(RESULTS / f"policy-{method}.json", result)
