"""Roll out a trained Q-network for N episodes and save the scores (+ the histogram, plot (iii)).

    python dqn/evaluate.py --ckpt results/cartpole/main_s0/best.pt --episodes 500
    python dqn/evaluate.py --ckpt results/mspacman/ddqn_s0/final.pt --episodes 500 --eps 0.01

Episodes run in --n-envs environments at once (one batched forward pass per step). Episode i uses
reset seed --seed + i, so the evaluation is reproducible. Output: <run dir>/eval_<tag>.json and
<run dir>/hist_<tag>.png.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dqn.agent import build_net  # noqa: E402
from dqn.envs import GAMES, FrameStack, make_env, to_frame  # noqa: E402


def load_net(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    hidden = tuple(int(x) for x in ck["hidden"].split(",")) if ck.get("hidden") else ()
    net = build_net(ck["game"], GAMES[ck["game"]]["n_actions"], hidden).to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck


@torch.no_grad()
def rollout(net, game, episodes, eps=0.0, seed=0, n_envs=8, device="cpu", env_kwargs=None,
            record_q=False):
    """Returns dict(scores, lengths[, q_start]) for `episodes` episodes."""
    h = GAMES[game]["history"]
    nA = GAMES[game]["n_actions"]
    envs = [make_env(game, **(env_kwargs or {})) for _ in range(min(n_envs, episodes))]
    stacks = [FrameStack(h) for _ in envs]
    rng = np.random.default_rng(seed + 12345)
    states, scores, lengths, ids = [], [], [], []
    next_id = 0
    res = {"scores": [None] * episodes, "lengths": [None] * episodes, "q_start": [None] * episodes}
    for k, env in enumerate(envs):
        obs, _ = env.reset(seed=seed + next_id)
        states.append(stacks[k].reset(to_frame(game, obs)))
        scores.append(0.0)
        lengths.append(0)
        ids.append(next_id)
        next_id += 1
    active = list(range(len(envs)))
    first_q = {}
    while active:
        x = torch.as_tensor(np.stack([states[k] for k in active]), device=device)
        q = net(x).float().cpu().numpy()
        for j, k in enumerate(active):
            if lengths[k] == 0:
                first_q[ids[k]] = float(q[j].max())
        greedy = q.argmax(1)
        still = []
        for j, k in enumerate(active):
            a = int(rng.integers(nA)) if rng.random() < eps else int(greedy[j])
            obs, r, term, trunc, _ = envs[k].step(a)
            states[k] = stacks[k].push(to_frame(game, obs))
            scores[k] += r
            lengths[k] += 1
            if term or trunc:
                i = ids[k]
                res["scores"][i], res["lengths"][i], res["q_start"][i] = scores[k], lengths[k], first_q[i]
                if next_id < episodes:
                    obs, _ = envs[k].reset(seed=seed + next_id)
                    states[k] = stacks[k].reset(to_frame(game, obs))
                    scores[k], lengths[k], ids[k] = 0.0, 0, next_id
                    next_id += 1
                    still.append(k)
            else:
                still.append(k)
        active = still
    for env in envs:
        env.close()
    return res


def plot_hist(scores, path, title, xlabel="episode reward"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = np.asarray(scores, dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    if np.ptp(s) == 0:
        ax.bar([s[0]], [len(s)], width=max(1.0, abs(s[0]) * 0.02), color="#4C72B0")
    else:
        ax.hist(s, bins=min(40, len(np.unique(s))), color="#4C72B0", edgecolor="white")
    ax.axvline(s.mean(), color="#C44E52", lw=2, label=f"mean {s.mean():.1f} ± {s.std():.1f} (std)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("number of episodes")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--eps", type=float, default=0.0, help="epsilon of the evaluation policy")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--sticky", type=float, default=None, help="MsPacman repeat_action_probability")
    p.add_argument("--tag", default=None)
    p.add_argument("--title", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--replot", action="store_true", help="only redraw the histogram from eval_<tag>.json")
    a = p.parse_args()
    if a.replot:
        tag = a.tag or os.path.splitext(os.path.basename(a.ckpt))[0]
        run_dir = os.path.dirname(os.path.abspath(a.ckpt))
        ev = json.load(open(os.path.join(run_dir, f"eval_{tag}.json")))
        game = torch.load(a.ckpt, map_location="cpu", weights_only=False)["game"]
        plot_hist(ev["scores"], os.path.join(run_dir, f"hist_{tag}.png"), a.title or tag,
                  "episode length = reward" if game == "cartpole" else "episode score")
        return
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    net, ck = load_net(a.ckpt, device)
    kw = {} if a.sticky is None else dict(repeat_action_probability=a.sticky)
    res = rollout(net, ck["game"], a.episodes, a.eps, a.seed, a.n_envs, device, kw)
    s = np.array(res["scores"], dtype=float)
    tag = a.tag or os.path.splitext(os.path.basename(a.ckpt))[0]
    run_dir = os.path.dirname(os.path.abspath(a.ckpt))
    out = dict(ckpt=a.ckpt, ckpt_episode=ck.get("episode"), episodes=a.episodes, eps=a.eps, seed=a.seed,
               sticky=a.sticky, mean=float(s.mean()), std=float(s.std()), median=float(np.median(s)),
               min=float(s.min()), max=float(s.max()), **res)
    with open(os.path.join(run_dir, f"eval_{tag}.json"), "w") as f:
        json.dump(out, f)
    game = "CartPole-v1" if ck["game"] == "cartpole" else "MsPacman-v5"
    title = a.title or f"{game}: {a.episodes} evaluation episodes ({tag}, ε = {a.eps})"
    plot_hist(s, os.path.join(run_dir, f"hist_{tag}.png"), title,
              "episode length = reward" if ck["game"] == "cartpole" else "episode score")
    print(f"{a.ckpt}: {a.episodes} episodes, mean {s.mean():.2f}, std {s.std():.2f}, "
          f"min {s.min():.0f}, max {s.max():.0f}")


if __name__ == "__main__":
    main()
