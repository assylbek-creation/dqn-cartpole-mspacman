"""Required training plots of one run: (i) max Q-value vs episode, (ii) episode reward + 100-episode MA.

    python dqn/plots.py --run results/cartpole/main/s0 --title "CartPole-v1, seed 0"

Max-Q definitions (all logged in train.csv, see report):
  q_mean  = mean over the episode's steps of max_a Q(s_t, a) (the states the agent actually visited);
  q_start = max_a Q(s_0, a) at the episode's first state;
  q_probe = mean of max_a Q over a fixed set of 1000 states sampled once from the replay buffer at the
            start of learning (Mnih et al., 2015) -- independent of where the current policy goes.
Output: <run>/plot_maxq.png, <run>/plot_rewards.png.
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def read_csv(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]) for k in rows[0]}


def moving_average(x, w=100):
    """Mean of the last w values (fewer at the start)."""
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - w)
    return (c[idx] - c[lo]) / (idx - lo)


def plot_maxq(d, path, title, gamma=None, q_ref=None):
    ep = d["episode"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ep, d["q_max"], color="#DD8452", lw=0.6, alpha=0.5, label=r"max over episode of $\max_a Q(s_t,a)$")
    ax.plot(ep, d["q_mean"], color="#4C72B0", lw=0.8, alpha=0.8,
            label=r"episode mean of $\max_a Q(s_t,a)$ (visited states)")
    ax.plot(ep, d["q_probe"], color="black", lw=1.5, label=r"mean $\max_a Q$ on 1000 fixed probe states")
    if q_ref is not None:
        ax.axhline(q_ref[0], color="#C44E52", ls="--", lw=1.2, label=q_ref[1])
    ax.set_xlabel("training episode")
    ax.set_ylabel("max Q-value")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rewards(d, path, title, solved=None, ev=None):
    ep = d["episode"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ep, d["score"], color="#4C72B0", lw=0.6, alpha=0.45, label="episode reward (ε-greedy training episode)")
    ax.plot(ep, moving_average(d["score"]), color="#C44E52", lw=2, label="moving average (last 100 episodes)")
    if ev is not None and len(ev.get("episode", [])):
        ax.plot(ev["episode"], ev["mean"], "o", ms=2.5, color="#55A868", alpha=0.8,
                label="periodic greedy evaluation (mean)")
    if solved is not None:
        ax.axhline(solved, color="gray", ls=":", lw=1, label=f"maximum ({solved})")
    ax.set_xlabel("training episode")
    ax.set_ylabel("episode reward (game score)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--title", default="")
    a = p.parse_args()
    d = read_csv(os.path.join(a.run, "train.csv"))
    game = "cartpole" if "cartpole" in a.run else "mspacman"
    if game == "cartpole":
        q_ref = (20.0, r"$1/(1-\gamma) = 20$ (value of never failing)")
        solved = 500
    else:
        q_ref, solved = None, None
    plot_maxq(d, os.path.join(a.run, "plot_maxq.png"), f"{a.title}: max Q-value vs training episode", q_ref=q_ref)
    ev_path = os.path.join(a.run, "eval.csv")
    ev = read_csv(ev_path) if os.path.exists(ev_path) and len(open(ev_path).readlines()) > 1 else None
    plot_rewards(d, os.path.join(a.run, "plot_rewards.png"), f"{a.title}: episode reward vs training episode",
                 solved, ev)
    print("plots written to", a.run)


if __name__ == "__main__":
    main()
