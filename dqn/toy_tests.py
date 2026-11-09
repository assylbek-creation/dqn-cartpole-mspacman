"""Validation of the DQN core (same DQNAgent and FrameReplayBuffer as the games) on toy MDPs with known Q*.

    python dqn/toy_tests.py              # ~2 min on a laptop CPU -> results/toy/toy_tests.json + figures

T1 chain: states 0..n-1, actions left/right, deterministic; reaching state n-1 gives +1 and terminates;
   start state uniform in 0..n-2, time limit 30 (truncation). Q*(s,right) = gamma^(n-2-s),
   Q*(s,left) = gamma * V*(max(s-1, 0)). Check: max |Q - Q*| over all (s, a) and greedy policy = right.
T2 corridor: reward +1 every step, never terminates, time limit T = 50 (truncation only). With correct
   bootstrapping Q* = 1/(1-gamma) = 10 (gamma 0.9) for every state. Treating truncation as terminal makes
   1/T of the targets equal to r, so the MSE fixed point becomes 1/(1-gamma(1-1/T)) = 8.475; with the Huber
   loss the clipped terminal errors move it to 9.796 (see corridor_fixed_point). Plus gamma = 0.5 -> 2.
T3 overestimation: state A -(reward 0)-> state B; in B, 10 actions, each gives reward N(0, 1) and
   terminates. Q*(A, .) = 0 and Q*(B, .) = 0. Vanilla DQN bootstraps A from max_a Q(B, a), a max over noisy
   estimates -> positive bias; Double DQN decouples selection and evaluation -> smaller bias.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dqn.agent import MLP, DQNAgent  # noqa: E402
from dqn.replay import FrameReplayBuffer  # noqa: E402

OUT = "results/toy"


class Chain:
    def __init__(self, n=8, T=30, seed=0):
        self.n, self.T, self.rng = n, T, np.random.default_rng(seed)
        self.n_actions, self.obs_dim = 2, n

    def obs(self):
        o = np.zeros(self.n, np.float32)
        o[self.s] = 1
        return o

    def reset(self):
        self.s, self.t = int(self.rng.integers(0, self.n - 1)), 0
        return self.obs()

    def step(self, a):
        self.t += 1
        self.s = min(self.s + 1, self.n - 1) if a == 1 else max(self.s - 1, 0)
        term = self.s == self.n - 1
        return self.obs(), float(term), term, (self.t >= self.T and not term)

    def q_star(self, gamma):
        V = np.array([gamma ** (self.n - 2 - s) for s in range(self.n - 1)])
        Q = np.zeros((self.n - 1, 2))
        for s in range(self.n - 1):
            Q[s, 1] = gamma ** (self.n - 2 - s)
            Q[s, 0] = gamma * V[max(s - 1, 0)]
        return Q


class Corridor:
    """Reward 1 per step, no termination, time limit T. States 0..n-1 visited cyclically."""

    def __init__(self, n=5, T=50, seed=0):
        self.n, self.T, self.rng = n, T, np.random.default_rng(seed)
        self.n_actions, self.obs_dim = 2, n

    def obs(self):
        o = np.zeros(self.n, np.float32)
        o[self.s] = 1
        return o

    def reset(self):
        self.s, self.t = int(self.rng.integers(self.n)), 0
        return self.obs()

    def step(self, a):
        self.t += 1
        self.s = (self.s + (1 if a == 1 else -1)) % self.n
        return self.obs(), 1.0, False, self.t >= self.T


class NoisyBandit:
    """A -> B (reward 0), then one of 10 actions with reward N(0,1) and termination."""

    def __init__(self, n_actions=10, seed=0):
        self.n_actions, self.obs_dim, self.rng = n_actions, 2, np.random.default_rng(seed)

    def obs(self):
        return np.eye(2, dtype=np.float32)[self.s]

    def reset(self):
        self.s = 0
        return self.obs()

    def step(self, a):
        if self.s == 0:
            self.s = 1
            return self.obs(), 0.0, False, False
        return self.obs(), float(self.rng.normal()), True, False


def train_toy(env, gamma, steps, seed=0, double=False, trunc_terminal=False, lr=1e-3, hidden=(64,),
              target_update=200, eps=0.3, batch=64, loss="huber"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    agent = DQNAgent(MLP(env.obs_dim, env.n_actions, hidden), env.n_actions, gamma, lr, "cpu", double=double,
                     loss=loss)
    buf = FrameReplayBuffer(100_000, (env.obs_dim,), np.float32, 1, seed=seed)
    o = env.reset()
    buf.start_episode(o)
    for t in range(1, steps + 1):
        q = agent.q_values(o[None, None])[0]
        a = int(rng.integers(env.n_actions)) if rng.random() < eps else int(q.argmax())
        o, r, term, trunc = env.step(a)
        buf.add(a, r, term or (trunc_terminal and trunc), o, t)
        if term or trunc:
            o = env.reset()
            buf.start_episode(o)
        if t > 500:
            agent.update(buf.sample(batch))
        if t % target_update == 0:
            agent.sync_target()
    return agent


def corridor_fixed_point(gamma, p, loss):
    """Q at which the expected loss gradient vanishes when a fraction p of targets are terminal (y = 1)
    and the rest bootstrap (y = 1 + gamma Q). MSE: mean of the targets, Q = 1/(1 - gamma(1-p)).
    Huber (delta 1): (1-p) clip(1 + gamma Q - Q) + p clip(1 - Q) = 0 -- the large terminal errors are
    clipped to -1, so the fixed point lies between the mean and the median of the targets."""
    if p == 0 or loss == "mse":
        return 1 / (1 - gamma * (1 - p))
    from scipy.optimize import brentq
    h = lambda e: np.clip(e, -1, 1)  # noqa: E731
    return brentq(lambda q: (1 - p) * h(1 + gamma * q - q) + p * h(1 - q), 0.5, 1 / (1 - gamma) + 1)


def all_states(n):
    return np.eye(n, dtype=np.float32)[:, None, :]


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}

    # ---- T1 chain
    gamma = 0.9
    t1 = []
    for seed in range(3):
        env = Chain(n=8, seed=seed)
        agent = train_toy(env, gamma, 15_000, seed=seed)
        Q = agent.q_values(all_states(8))[:7]
        Qs = env.q_star(gamma)
        t1.append(dict(seed=seed, max_abs_err=float(np.abs(Q - Qs).max()),
                       greedy_right=bool((Q.argmax(1) == 1).all()), Q=Q.round(4).tolist()))
    res["T1_chain"] = dict(gamma=gamma, Q_star=Chain(8).q_star(gamma).round(4).tolist(), runs=t1)
    print("T1 chain: max|Q-Q*| per seed", [round(r["max_abs_err"], 4) for r in t1],
          "greedy=right:", [r["greedy_right"] for r in t1])

    # ---- T2 corridor, truncation handling, gamma and the loss
    t2 = []
    for g, tt, loss, batch in [(0.9, False, "huber", 64), (0.9, True, "mse", 64), (0.9, True, "mse", 1024),
                               (0.9, True, "huber", 64), (0.5, False, "huber", 64), (0.5, True, "huber", 64)]:
        T = 50
        pred = corridor_fixed_point(g, 1 / T if tt else 0.0, loss)
        vals = []
        for seed in range(3):
            env = Corridor(T=T, seed=seed)
            agent = train_toy(env, g, 20_000, seed=seed, trunc_terminal=tt, eps=0.5, loss=loss,
                              batch=batch)
            vals.append(float(agent.q_values(all_states(5)).mean()))
        t2.append(dict(gamma=g, truncation_as_terminal=tt, loss=loss, batch=batch, predicted=pred,
                       learned_mean_Q=float(np.mean(vals)), learned_per_seed=vals))
        print(f"T2 corridor gamma={g} trunc_as_terminal={tt} loss={loss} batch={batch}: predicted {pred:.3f}, "
              f"learned {np.mean(vals):.3f}")
    res["T2_corridor"] = t2

    # ---- T3 overestimation, vanilla vs double
    t3 = []
    for double in (False, True):
        qa, qb = [], []
        for seed in range(10):
            env = NoisyBandit(seed=seed)
            agent = train_toy(env, 0.99, 6000, seed=seed, double=double, lr=1e-3, eps=1.0, target_update=100,
                              hidden=(64,))
            Q = agent.q_values(all_states(2))
            qa.append(float(Q[0].max()))
            qb.append(float(Q[1].max()))
        t3.append(dict(double=double, maxQ_A_mean=float(np.mean(qa)), maxQ_A=qa, maxQ_B_mean=float(np.mean(qb))))
        print(f"T3 {'double' if double else 'vanilla'}: max_a Q(A,a) = {np.mean(qa):.3f} (true 0), "
              f"max_a Q(B,a) = {np.mean(qb):.3f} (true 0)")
    res["T3_overestimation"] = t3

    with open(os.path.join(OUT, "toy_tests.json"), "w") as f:
        json.dump(res, f, indent=1)
    plot(res)


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    Qs = np.array(res["T1_chain"]["Q_star"])
    Q = np.array(res["T1_chain"]["runs"][0]["Q"])
    s = np.arange(len(Qs))
    for a, c, name in [(1, "#4C72B0", "right"), (0, "#DD8452", "left")]:
        axs[0].plot(s, Qs[:, a], "o-", color=c, label=f"Q*(s,{name}) exact")
        axs[0].plot(s, Q[:, a], "x--", color=c, ms=9, label=f"Q(s,{name}) DQN")
    axs[0].set_xlabel("state")
    axs[0].set_ylabel("Q")
    axs[0].set_title("T1 chain (γ=0.9): DQN vs exact Q*")
    axs[0].legend(fontsize=7)
    labels = [f"γ={r['gamma']}\n{'trunc=term' if r['truncation_as_terminal'] else 'bootstrap'}\n{r['loss']}"
              for r in res["T2_corridor"]]
    x = np.arange(len(labels))
    axs[1].bar(x - 0.2, [r["predicted"] for r in res["T2_corridor"]], 0.4, label="predicted fixed point")
    axs[1].bar(x + 0.2, [r["learned_mean_Q"] for r in res["T2_corridor"]], 0.4, label="learned mean Q")
    axs[1].set_xticks(x, labels, fontsize=8)
    axs[1].set_title("T2 corridor, time limit 50")
    axs[1].legend(fontsize=7)
    t3 = res["T3_overestimation"]
    axs[2].bar(["vanilla DQN", "Double DQN"], [r["maxQ_A_mean"] for r in t3], color=["#C44E52", "#55A868"])
    for i, r in enumerate(t3):
        axs[2].scatter([i] * len(r["maxQ_A"]), r["maxQ_A"], color="k", s=12, zorder=3)
    axs[2].axhline(0, color="k", lw=0.8)
    axs[2].set_title("T3 overestimation: max_a Q(A,a), true value 0")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "toy_tests.png"), dpi=150)


if __name__ == "__main__":
    main()
