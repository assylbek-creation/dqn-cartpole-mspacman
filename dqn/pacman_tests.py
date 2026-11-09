"""MsPacman-v5 validation experiments. Run after training (any device; ~20-40 min on CPU):

    python dqn/pacman_tests.py --runs results/mspacman/dqn_s0 results/mspacman/ddqn_s0 --ckpt final.pt

P1 trained agent vs baselines (uniform random policy, always-same-action policies): 500/100 episodes,
   Welch t-test and Mann-Whitney U, effect size.
P2 learning trend inside training: first vs last 500 training episodes (Mann-Whitney), Spearman rho of
   score vs episode index.
P3 Q vs Monte Carlo return (clipped rewards, life loss = terminal, gamma = 0.99, i.e. exactly the quantity
   Q is trained to predict) on evaluation episodes -> over/under-estimation, per run (DQN vs Double DQN).
P4 Q around life losses (non-standard plot): event-triggered average of max_a Q in a window around each
   life loss. Prediction: Q drops in the steps before a death (no future reward after the "terminal") and
   recovers after the respawn.
P5 determinism: with sticky actions off and a greedy policy the game is deterministic -> every
   evaluation episode identical (std 0); with the default sticky actions 0.25 it is not.
P6 evaluation epsilon: eps = 0 / 0.01 / 0.05 / 0.2 (100 episodes each).
P7 preprocessing: colour collisions of the given grey-scale map on real frames; value range; crop.
P8 greedy action distribution (9 actions) on evaluation episodes.
P9 (non-standard plot) saliency: |d max_a Q / d input| over a frame.
P10 first 10 steps of an episode: frame stack at reset, Q-values, action, reward, lives.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dqn.envs import FrameStack, make_env, mspacman_color, pacman_frame, preprocess_observation  # noqa: E402
from dqn.evaluate import load_net, rollout  # noqa: E402
from dqn.plots import read_csv  # noqa: E402

ACTIONS = ["NOOP", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT", "DOWNRIGHT", "DOWNLEFT"]


def play(net, n, eps=0.01, seed=0, sticky=None, device="cpu", record=False):
    """Single-env rollouts that also record per-step Q, actions, clipped rewards and life losses."""
    kw = {} if sticky is None else dict(repeat_action_probability=sticky)
    env = make_env("mspacman", **kw)
    rng = np.random.default_rng(seed)
    stack = FrameStack(4)
    eps_out = []
    for i in range(n):
        obs, info = env.reset(seed=seed + i)
        s = stack.reset(pacman_frame(obs))
        lives = info["lives"]
        ep = dict(score=0.0, q=[], qsa=[], a=[], r=[], life_lost=[], changed=[])
        prev = pacman_frame(obs)
        done = False
        while not done:
            with torch.no_grad():
                q = net(torch.as_tensor(s[None], device=device)).float().cpu().numpy()[0]
            a = int(rng.integers(9)) if rng.random() < eps else int(q.argmax())
            obs, r, te, tr, info = env.step(a)
            f = pacman_frame(obs)
            s = stack.push(f)
            ep["score"] += r
            if record:
                ep["changed"].append(int((f != prev).sum()))
                prev = f
                ep["q"].append(float(q.max()))
                ep["qsa"].append(float(q[a]))
                ep["a"].append(a)
                ep["r"].append(float(np.clip(r, -1, 1)))
                ep["life_lost"].append(info["lives"] < lives)
            lives = info["lives"]
            done = te or tr
        eps_out.append(ep)
    env.close()
    return eps_out


def random_scores(n, seed, policy="random"):
    env = make_env("mspacman")
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        env.reset(seed=seed + i)
        tot, done = 0.0, False
        while not done:
            a = int(rng.integers(9)) if policy == "random" else int(policy)
            _, r, te, tr, _ = env.step(a)
            tot += r
            done = te or tr
        out.append(tot)
    return np.array(out)


def p1_baselines(runs, ckpt, out, n=500):
    res = {}
    cache = f"{out}/baseline_scores.json"
    if os.path.exists(cache):
        base = json.load(open(cache))
    else:
        base = {"random": random_scores(n, 3_000_000).tolist()}
        for a in range(9):
            base[f"always_{ACTIONS[a]}"] = random_scores(20, 3_100_000 + a * 100, policy=a).tolist()
        json.dump(base, open(cache, "w"))
    rnd = np.array(base["random"])
    res["random"] = dict(mean=float(rnd.mean()), std=float(rnd.std()), n=len(rnd))
    for k, v in base.items():
        if k != "random":
            res[k] = dict(mean=float(np.mean(v)), std=float(np.std(v)), n=len(v))
    for run in runs:
        ev = json.load(open(os.path.join(run, f"eval_{os.path.splitext(ckpt)[0]}.json")))
        s = np.array(ev["scores"], float)
        t = stats.ttest_ind(s, rnd, equal_var=False)
        u = stats.mannwhitneyu(s, rnd, alternative="greater")
        res[run] = dict(mean=float(s.mean()), std=float(s.std()), n=len(s), welch_t=float(t.statistic),
                        welch_p=float(t.pvalue), mannwhitney_p_greater=float(u.pvalue),
                        cohens_d=float((s.mean() - rnd.mean()) / np.sqrt((s.var() + rnd.var()) / 2)),
                        prob_superiority=float(u.statistic / (len(s) * len(rnd))))
    print("P1", json.dumps(res, indent=1))
    json.dump(res, open(f"{out}/p1_baselines.json", "w"), indent=1)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bins = np.linspace(0, max(max(np.array(json.load(open(os.path.join(r, f"eval_{os.path.splitext(ckpt)[0]}.json")))
                                                    ["scores"]).max() for r in runs), rnd.max()), 50)
    ax.hist(rnd, bins=bins, alpha=0.6, label=f"uniform random policy (mean {rnd.mean():.0f})", color="gray")
    for run, c in zip(runs, ["#4C72B0", "#C44E52", "#55A868", "#8172B3", "#DD8452", "#937860"]):
        s = np.array(json.load(open(os.path.join(run, f"eval_{os.path.splitext(ckpt)[0]}.json")))["scores"])
        ax.hist(s, bins=bins, alpha=0.55, color=c, label=f"{os.path.basename(run)} (mean {s.mean():.0f})")
    ax.set_xlabel("episode score")
    ax.set_ylabel("episodes")
    ax.set_title(f"P1: trained networks vs random policy ({n} episodes each)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/p1_baselines.png", dpi=150)
    plt.close(fig)


def baselines_only(out, n=500):
    """Compute and cache the baseline scores (no trained network needed)."""
    cache = f"{out}/baseline_scores.json"
    base = {"random": random_scores(n, 3_000_000).tolist()}
    for a in range(9):
        base[f"always_{ACTIONS[a]}"] = random_scores(20, 3_100_000 + a * 100, policy=a).tolist()
    json.dump(base, open(cache, "w"))
    print("baselines:", {k: round(float(np.mean(v)), 1) for k, v in base.items()})


def p2_trend(runs, out):
    res = {}
    for run in runs:
        d = read_csv(os.path.join(run, "train.csv"))
        sc = d["score"]
        k = min(500, len(sc) // 2)
        u = stats.mannwhitneyu(sc[-k:], sc[:k], alternative="greater")
        rho = stats.spearmanr(np.arange(len(sc)), sc)
        res[run] = dict(episodes=len(sc), first_k=k, first_mean=float(sc[:k].mean()), last_mean=float(sc[-k:].mean()),
                        mannwhitney_p=float(u.pvalue), spearman_rho=float(rho.statistic),
                        spearman_p=float(rho.pvalue), best_ma100=float(np.max(np.convolve(sc, np.ones(100) / 100,
                                                                                             "valid"))))
    print("P2", json.dumps(res, indent=1))
    json.dump(res, open(f"{out}/p2_trend.json", "w"), indent=1)


def mc_returns(r, life_lost, gamma=0.99):
    G = np.zeros(len(r))
    acc = 0.0
    for t in range(len(r) - 1, -1, -1):
        if life_lost[t]:
            acc = 0.0           # life loss is a terminal for learning: no bootstrap beyond it
        acc = r[t] + gamma * acc
        G[t] = acc
    return G


def p3_p4_p8(runs, ckpt, out, n=20, device="cpu"):
    res = {}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for run, c in zip(runs, ["#4C72B0", "#C44E52", "#55A868", "#8172B3", "#DD8452", "#937860"]):
        net, _ = load_net(os.path.join(run, ckpt), device)
        eps_ = play(net, n, eps=0.01, seed=4_000_000, device=device, record=True)
        q_all, g_all, windows, acts, chg = [], [], [], [], []
        for e in eps_:
            G = mc_returns(np.array(e["r"]), np.array(e["life_lost"]))
            # drop the last 300 steps of the episode only if it was truncated (no truncation here in practice)
            q_all.append(np.array(e["qsa"]))
            g_all.append(G)
            acts += e["a"]
            q = np.array(e["q"])
            for t in np.nonzero(e["life_lost"])[0]:
                if t - 80 >= 0 and t + 40 < len(q):
                    windows.append(q[t - 80:t + 40])
                    chg.append(np.array(e["changed"][t - 80:t + 40]))
        Q, G = np.concatenate(q_all), np.concatenate(g_all)
        W = np.array(windows)
        counts = np.bincount(acts, minlength=9) / len(acts)
        res[run] = dict(mean_Q_sa=float(Q.mean()), mean_MC=float(G.mean()), mean_bias=float((Q - G).mean()),
                        rel_bias=float((Q - G).mean() / G.mean()), corr=float(np.corrcoef(Q, G)[0, 1]),
                        life_loss_events=len(W),
                        q_80_before=float(W[:, 0].mean()) if len(W) else None,
                        q_5_before=float(W[:, 75].mean()) if len(W) else None,
                        q_at_loss=float(W[:, 80].mean()) if len(W) else None,
                        q_20_after=float(W[:, 100].mean()) if len(W) else None,
                        q_40_after=float(W[:, 119].mean()) if len(W) else None,
                        q_curve=W.mean(0).round(3).tolist() if len(W) else None,
                        changed_pixels_curve=np.mean(chg, 0).round(1).tolist() if len(W) else None,
                        action_freq={ACTIONS[i]: float(counts[i]) for i in range(9)},
                        action_entropy_bits=float(-(counts[counts > 0] * np.log2(counts[counts > 0])).sum()),
                        mean_score=float(np.mean([e["score"] for e in eps_])))
        if len(W):
            t = np.arange(-80, 40)
            ax.plot(t, W.mean(0), color=c, lw=2, label=f"{os.path.basename(run)} ({len(W)} life losses)")
            ax.fill_between(t, np.percentile(W, 25, 0), np.percentile(W, 75, 0), color=c, alpha=0.15)
            if run == runs[0]:
                ax2 = ax.twinx()
                ax2.plot(t, np.mean(chg, 0), color="gray", lw=0.8, ls=":")
                ax2.set_ylabel("pixels changed vs previous frame (dotted, first run)", color="gray", fontsize=8)
                ax2.tick_params(axis="y", colors="gray")
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.axvspan(-18, 0, color="#C44E52", alpha=0.07)
    ax.axvspan(0, 30, color="gray", alpha=0.07)
    ax.text(-17, ax.get_ylim()[1] * 0.97, "caught:\ndeath animation", fontsize=7, va="top")
    ax.text(1, ax.get_ylim()[1] * 0.97, "respawn pause\n(no control)", fontsize=7, va="top")
    ax.set_xlabel("steps relative to the life loss (0 = step on which the life is lost)")
    ax.set_ylabel(r"$\max_a Q(s_t,a)$ (mean, IQR band)")
    ax.set_title("P4: Q-value around life losses (event-triggered average)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/p4_q_around_life_loss.png", dpi=150)
    plt.close(fig)
    with open(f"{out}/p3_table.tex", "w") as f:
        for run, r in res.items():
            f.write(f"\\texttt{{{os.path.basename(run).replace('_', chr(92) + '_')}}} & {r['mean_Q_sa']:.2f} & "
                    f"{r['mean_MC']:.2f} & ${r['mean_bias']:+.2f}$ & ${100 * r['rel_bias']:+.0f}\\%$ & {r['corr']:.2f} \\\\\n")
    print("P3/P4/P8", json.dumps(res, indent=1))
    json.dump(res, open(f"{out}/p3_p4_p8.json", "w"), indent=1)


def p5_p6(run, ckpt, out, device="cpu"):
    net, _ = load_net(os.path.join(run, ckpt), device)
    res = {}
    for sticky in (0.0, 0.25):
        s = [e["score"] for e in play(net, 10, eps=0.0, seed=5_000_000, sticky=sticky, device=device)]
        res[f"greedy_sticky_{sticky}"] = dict(scores=s, std=float(np.std(s)))
    for eps in (0.0, 0.01, 0.05, 0.2):
        r = rollout(net, "mspacman", 100, eps, seed=6_000_000, n_envs=10, device=device)
        res[f"eps_{eps}"] = dict(mean=float(np.mean(r["scores"])), std=float(np.std(r["scores"])),
                                 mean_length=float(np.mean(r["lengths"])))
    print("P5/P6", json.dumps(res, indent=1))
    json.dump(res, open(f"{out}/p5_p6_{os.path.basename(run)}.json", "w"), indent=1)


def p7_preprocessing(out, n_frames=3000):
    env = make_env("mspacman")
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    colours = {}
    ranges = []
    for i in range(n_frames):
        obs, _, te, tr, _ = env.step(int(rng.integers(9)))
        crop = obs[1:176:2, ::2].reshape(-1, 3)
        for c in np.unique(crop, axis=0):
            colours[tuple(int(v) for v in c)] = None
        p = preprocess_observation(obs)
        ranges.append((int(p.min()), int(p.max())))
        if te or tr:
            obs, _ = env.reset()
    grey = {}
    for c in colours:
        s = sum(c)
        g = -128 if s == mspacman_color else s // 3 - 128
        grey.setdefault(g, []).append(c)
    collisions = {g: cs for g, cs in grey.items() if len(cs) > 1}
    res = dict(distinct_colours_in_crop=len(colours), distinct_grey_values=len(grey),
               collisions={str(k): v for k, v in collisions.items()},
               min_value=min(r[0] for r in ranges), max_value=max(r[1] for r in ranges),
               extreme_white=int(preprocess_observation(np.full((210, 160, 3), 255, np.uint8)).max()),
               extreme_black=int(preprocess_observation(np.zeros((210, 160, 3), np.uint8)).min()),
               mspacman_colour_value=-128, black_value=0 // 3 - 128)
    print("P7", json.dumps(res, indent=1))
    json.dump(res, open(f"{out}/p7_preprocessing.json", "w"), indent=1)
    # figure: raw frame, preprocessed frame
    fig, axs = plt.subplots(1, 2, figsize=(8, 4.5))
    axs[0].imshow(obs)
    axs[0].axhline(176, color="r", lw=1)
    axs[0].set_title("raw 210×160 RGB (red: crop limit, row 176)")
    axs[1].imshow(preprocess_observation(obs)[:, :, 0], cmap="gray", vmin=-128, vmax=127)
    axs[1].set_title("preprocessed 88×80 int8")
    for a in axs:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(f"{out}/p7_preprocessing.png", dpi=150)
    plt.close(fig)


def p9_saliency(run, ckpt, out, device="cpu"):
    net, _ = load_net(os.path.join(run, ckpt), device)
    env = make_env("mspacman")
    stack = FrameStack(4)
    obs, _ = env.reset(seed=123)
    s = stack.reset(pacman_frame(obs))
    rng = np.random.default_rng(0)
    picks = []
    for t in range(600):
        with torch.no_grad():
            q = net(torch.as_tensor(s[None], device=device)).cpu().numpy()[0]
        a = int(q.argmax()) if rng.random() > 0.01 else int(rng.integers(9))
        obs, _, te, tr, _ = env.step(a)
        s = stack.push(pacman_frame(obs))
        if t in (100, 250, 400, 550):
            picks.append((t, obs.copy(), s.copy()))
        if te or tr:
            break
    fig, axs = plt.subplots(1, len(picks), figsize=(3.3 * len(picks), 4))
    for ax, (t, raw, st) in zip(np.atleast_1d(axs), picks):
        x = torch.as_tensor(st[None], device=device).float().requires_grad_(True)
        q = net.head(net.conv(x / 128.0))
        q.max().backward()
        sal = x.grad.abs().sum(1)[0].cpu().numpy()
        sal = sal / (sal.max() + 1e-12)
        ax.imshow(st[-1], cmap="gray", vmin=-128, vmax=127)
        ax.imshow(sal, cmap="hot", alpha=0.55)
        ax.set_title(f"t = {t}, greedy action {ACTIONS[int(q.argmax())]}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"P9: saliency |∂ max_a Q / ∂ input| (summed over the 4 stacked frames), {os.path.basename(run)}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/p9_saliency_{os.path.basename(run)}.png", dpi=150)
    plt.close(fig)
    # quantitative: share of the saliency mass within radius 8 (88x80 grid) of Ms Pac-Man, located by her
    # RGB colour in the raw frame, divided by the share of the area of that disc (1 = no preference)
    ratios = []
    obs, _ = env.reset(seed=321)
    s = stack.reset(pacman_frame(obs))
    yy, xx = np.mgrid[0:88, 0:80]
    for t in range(2000):
        with torch.no_grad():
            q = net(torch.as_tensor(s[None], device=device)).cpu().numpy()[0]
        a = int(q.argmax()) if rng.random() > 0.01 else int(rng.integers(9))
        if t % 10 == 0 and t > 80:
            pm = (obs[1:176:2, ::2].astype(int).sum(2) == mspacman_color)
            if pm.sum() >= 2:
                cy, cx = np.argwhere(pm).mean(0)
                x = torch.as_tensor(s[None], device=device).float().requires_grad_(True)
                net.head(net.conv(x / 128.0)).max().backward()
                sal = x.grad.abs().sum(1)[0].cpu().numpy()
                disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= 64
                ratios.append(float((sal[disc].sum() / sal.sum()) / disc.mean()))
        obs, _, te, tr, _ = env.step(a)
        s = stack.push(pacman_frame(obs))
        if te or tr:
            break
    res = dict(frames=len(ratios), mean_concentration_ratio=float(np.mean(ratios)),
               median_concentration_ratio=float(np.median(ratios)),
               frac_frames_ratio_gt_1=float(np.mean(np.array(ratios) > 1)))
    print("P9", os.path.basename(run), res)
    json.dump(res, open(f"{out}/p9_saliency_{os.path.basename(run)}.json", "w"), indent=1)


def p10_first_steps(run, ckpt, out, device="cpu"):
    net, _ = load_net(os.path.join(run, ckpt), device)
    env = make_env("mspacman")
    stack = FrameStack(4)
    obs, info = env.reset(seed=0)
    s = stack.reset(pacman_frame(obs))
    rows = [dict(reset_stack_identical_frames=bool(all(np.array_equal(s[0], s[k]) for k in range(4))))]
    for t in range(10):
        with torch.no_grad():
            q = net(torch.as_tensor(s[None], device=device)).cpu().numpy()[0]
        a = int(q.argmax())
        prev = s.copy()
        obs, r, te, tr, info = env.step(a)
        s = stack.push(pacman_frame(obs))
        rows.append(dict(t=t, Q=[round(float(v), 3) for v in q], action=ACTIONS[a], reward=r, lives=info["lives"],
                         stack_shifted=bool(np.array_equal(prev[1:], s[:3])),
                         pixels_changed_newest_frame=int((s[3] != prev[3]).sum())))
    # value during the no-control intro: the first reward comes at step 68 for any action, so the exact
    # value of step t < 68 is gamma^(68-t) * V(s_68) (no reward in between)
    Q = []
    for ep in range(10):
        obs, _ = env.reset(seed=ep)
        s = stack.reset(pacman_frame(obs))
        q = []
        for t in range(80):
            with torch.no_grad():
                qq = net(torch.as_tensor(s[None], device=device)).cpu().numpy()[0]
            q.append(float(qq.max()))
            obs, _, _, _, _ = env.step(int(qq.argmax()))
            s = stack.push(pacman_frame(obs))
        Q.append(q)
    Q = np.array(Q).mean(0)
    intro = dict(first_reward_step=68, q_by_step={t: round(float(Q[t]), 2) for t in (0, 10, 30, 50, 66, 67, 68, 70)},
                 consistent_value_by_step={t: round(float(0.99 ** (68 - t) * Q[68]), 2) for t in (0, 10, 30, 50, 66)})
    print("P10", json.dumps(rows, indent=1), json.dumps(intro, indent=1))
    json.dump(dict(first_steps=rows, intro_pause=intro), open(f"{out}/p10_first_steps.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--ckpt", default="final.pt")
    p.add_argument("--out", default="results/mspacman/tests")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(4)
    todo = a.only or ["p7", "p10", "p2", "p1", "p3", "p5", "p9"]
    for w in todo:
        if w == "baselines":
            baselines_only(a.out)
        elif w == "p1":
            p1_baselines(a.runs, a.ckpt, a.out)
        elif w == "p2":
            p2_trend(a.runs, a.out)
        elif w == "p3":
            p3_p4_p8(a.runs, a.ckpt, a.out, device=a.device)
        elif w == "p5":
            p5_p6(a.runs[0], a.ckpt, a.out, device=a.device)
        elif w == "p7":
            p7_preprocessing(a.out)
        elif w == "p9":
            for r in a.runs:
                p9_saliency(r, a.ckpt, a.out, device=a.device)
        elif w == "p10":
            p10_first_steps(a.runs[0], a.ckpt, a.out, device=a.device)
