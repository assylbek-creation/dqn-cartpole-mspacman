"""CartPole-v1 validation experiments (beyond unit tests). Run after the main runs and the test runs:

    xargs -P 10 -L 1 sh -c 'out=$0; python dqn/train.py --game cartpole --quiet "$@" --out $out' \
        < scripts/cartpole_test_jobs.txt                       # 21 training runs, ~15 min on 10 cores
    python dqn/cartpole_tests.py                               # analysis, ~5 min -> results/cartpole/tests/

V1 ablations / structure changes (3 seeds each, compared with the 3 first main seeds):
   predictions: gamma 0.9 / 0.95 / 0.99 -> Q on visited states ~ 1/(1-gamma) = 10 / 20 / 100;
   reward x2 -> Q doubles (40), policy unchanged; reward -1 per step -> the agent should learn to END
   episodes (shorter than a random policy, ~22 steps), Q ~ -(1-gamma^k)/(1-gamma) < 0;
   no target network / replay of only the last 128 transitions -> less stable;
   truncation treated as terminal -> Q below 20 (fraction p of targets lose the bootstrap term).
V2 Q vs Monte Carlo return along greedy episodes (time-limit awareness).
V3 determinism: identical training twice with one seed; fixed start state + greedy policy -> zero variance.
V4 first 10 steps of training traced by hand: TD targets recomputed in numpy from the target network,
   and one gradient step on a transition must move Q(s,a) towards its target.
V5 failure anatomy: why do the few failed test episodes end (pole angle or cart position)?
V6 (non-standard plot) greedy policy and action gap over the (theta, theta_dot) plane during training.
"""
import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dqn.agent import MLP, DQNAgent  # noqa: E402
from dqn.envs import make_env  # noqa: E402
from dqn.evaluate import load_net, rollout  # noqa: E402
from dqn.replay import FrameReplayBuffer  # noqa: E402
from dqn.train import parse_args, train  # noqa: E402

MAIN = "results/cartpole/main"
TESTS = "results/cartpole/tests"
torch.set_num_threads(4)


def read_train(run):
    rows = list(csv.DictReader(open(os.path.join(run, "train.csv"))))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def greedy_eval(ckpt, n=100, seed=7_000_000):
    net, ck = load_net(ckpt)
    r = rollout(net, "cartpole", n, 0.0, seed=seed, n_envs=10)
    return np.array(r["scores"], float)


def random_policy_lengths(n=1000, seed=0):
    env = make_env("cartpole")
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        env.reset(seed=seed + i)
        t, done = 0, False
        while not done:
            _, _, te, tr, _ = env.step(int(rng.integers(2)))
            t += 1
            done = te or tr
        out.append(t)
    return np.array(out)


# --------------------------------------------------------------------------- V1
def v1_ablations():
    groups = {"baseline (main config)": [f"{MAIN}/s{s}" for s in range(3)]}
    names = [("no_target", "no target network"), ("small_replay", "replay = last 128 transitions"),
             ("trunc_terminal", "truncation as terminal"), ("gamma0.9", "γ = 0.9"), ("gamma0.99", "γ = 0.99"),
             ("gamma0.99_double", "γ = 0.99, Double DQN"),
             ("reward_x2", "reward × 2"), ("reward_minus1", "reward −1 per step")]
    for key, label in names:
        groups[label] = sorted(glob.glob(f"{TESTS}/{key}_s*"))
    rnd = random_policy_lengths()
    out = {"random_policy_mean_length": float(rnd.mean())}
    for label, runs in groups.items():
        rows = []
        for run in runs:
            d = read_train(run)
            cfg = json.load(open(os.path.join(run, "config.json")))
            last = slice(-100, None)
            ev_final = greedy_eval(os.path.join(run, "final.pt"))
            ev_best = greedy_eval(os.path.join(run, "best.pt")) if os.path.exists(os.path.join(run, "best.pt")) \
                else ev_final
            n_steps = d["step"][-1]
            p_trunc = d["truncated"].sum() / n_steps     # fraction of transitions that are truncations
            rows.append(dict(run=run, gamma=cfg["gamma"], train_ma100_final=float(d["score"][last].mean()),
                             q_visited_final=float(d["q_mean"][last].mean()),
                             q_probe_final=float(d["q_probe"][-1]),
                             q_visited_peak=float(np.nanmax(d["q_mean"])),
                             greedy_final_mean=float(ev_final.mean()), greedy_best_mean=float(ev_best.mean()),
                             frac_eval_500=float(np.mean(np.genfromtxt(os.path.join(run, "eval.csv"), delimiter=",",
                                                                       names=True)["mean"] >= 500)),
                             first_ep_ma100_ge_400=int(np.argmax(np.convolve(d["score"], np.ones(100) / 100, "valid")
                                                                 >= 400)) + 100
                             if (np.convolve(d["score"], np.ones(100) / 100, "valid") >= 400).any() else None,
                             p_truncated_transitions=float(p_trunc),
                             frac_episodes_q_above_bound=float(np.mean(d["q_mean"] > 1 / (1 - cfg["gamma"]))),
                             # reward -1 per step: exact value of the visited states given the episode lengths L
                             # of the last 100 episodes: V(s_t) = -(1 - gamma^(L-t)) / (1 - gamma)
                             q_pred_from_lengths=float(np.mean(np.concatenate(
                                 [-(1 - cfg["gamma"] ** (L - np.arange(int(L)))) / (1 - cfg["gamma"])
                                  for L in d["length"][last]])))))
        g = rows[0]["gamma"]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
               if isinstance(rows[0][k], float) and k != "gamma"}
        pred = None
        if label.startswith("γ") or label.startswith("baseline"):  # value of never failing
            pred = 1 / (1 - g)
        elif label == "reward × 2":
            pred = 2 / (1 - g)
        elif label == "reward −1 per step":
            pred = agg["q_pred_from_lengths"]
        elif label == "truncation as terminal":
            p = agg["p_truncated_transitions"]
            pred = 1 / (1 - g * (1 - p))
        out[label] = dict(predicted_Q=pred, mean=agg, runs=rows)
        print(f"V1 {label:32s} pred Q {pred if pred is None else round(pred, 2)!s:>6}  "
              f"Q visited {agg['q_visited_final']:7.2f}  train MA100 {agg['train_ma100_final']:6.1f}  "
              f"greedy final {agg['greedy_final_mean']:6.1f}  greedy best {agg['greedy_best_mean']:6.1f}")
    json.dump(out, open(f"{TESTS}/v1_ablations.json", "w"), indent=1)

    # figure: Q curves of the gamma / reward groups + bars of performance
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    for label, color in [("γ = 0.9", "#55A868"), ("baseline (main config)", "#4C72B0"), ("γ = 0.99", "#8172B3"),
                         ("reward × 2", "#DD8452"), ("reward −1 per step", "#C44E52"),
                         ("truncation as terminal", "#937860")]:
        for i, run in enumerate(groups[label]):
            d = read_train(run)
            axs[0].plot(d["episode"], d["q_mean"], color=color, lw=0.6, alpha=0.7, label=label if i == 0 else None)
        if out[label]["predicted_Q"] is not None:
            axs[0].axhline(out[label]["predicted_Q"], color=color, ls="--", lw=1)
    axs[0].set_yscale("symlog", linthresh=10)
    axs[0].set_xlabel("training episode")
    axs[0].set_ylabel(r"episode mean of $\max_a Q$ (symlog)")
    axs[0].set_title("V1: learned Q vs prediction (dashed)")
    axs[0].legend(fontsize=7)
    labels = list(groups)
    x = np.arange(len(labels))
    fin = [out[l]["mean"]["greedy_final_mean"] for l in labels]
    bst = [out[l]["mean"]["greedy_best_mean"] for l in labels]
    axs[1].bar(x - 0.2, fin, 0.4, label="final network")
    axs[1].bar(x + 0.2, bst, 0.4, label="best periodic-eval network")
    for l_i, l in enumerate(labels):
        axs[1].scatter([l_i - 0.2] * len(out[l]["runs"]), [r["greedy_final_mean"] for r in out[l]["runs"]],
                       color="k", s=8, zorder=3)
    axs[1].axhline(out["random_policy_mean_length"], color="gray", ls=":", label="random policy")
    axs[1].set_xticks(x, labels, rotation=25, ha="right", fontsize=8)
    axs[1].set_ylabel("greedy episode length (100 episodes)")
    axs[1].set_title("V1: performance (3 seeds, dots = final net per seed)")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{TESTS}/v1_ablations.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- V2
def v2_q_vs_mc(run=f"{MAIN}/s0", n=20, gamma=0.95):
    net, _ = load_net(os.path.join(run, "selected.pt"))
    env = make_env("cartpole")
    Qs, Gs, Gb = [], [], []
    for i in range(n):
        o, _ = env.reset(seed=8_000_000 + i)
        obs, qsa, rews = [], [], []
        done = False
        while not done:
            with torch.no_grad():
                q = net(torch.tensor(o)[None, None])[0].numpy()
            a = int(q.argmax())
            qsa.append(q[a])
            o, r, te, tr, _ = env.step(a)
            rews.append(r)
            done = te or tr
        with torch.no_grad():
            v_last = float(net(torch.tensor(o)[None, None]).max()) if tr and not te else 0.0
        T = len(rews)
        G = np.zeros(T)
        Gboot = np.zeros(T)
        acc, accb = 0.0, v_last
        for t in range(T - 1, -1, -1):
            acc = rews[t] + gamma * acc
            accb = rews[t] + gamma * accb
            G[t], Gboot[t] = acc, accb
        Qs.append(np.array(qsa))
        Gs.append(G)
        Gb.append(Gboot)
    L = min(len(q) for q in Qs)
    Q = np.array([q[:L] for q in Qs])
    G = np.array([g[:L] for g in Gs])
    B = np.array([g[:L] for g in Gb])
    early = slice(0, min(400, L))
    res = dict(episodes=n, length=L, mean_abs_Q_minus_MC_t_lt_400=float(np.abs(Q[:, early] - G[:, early]).mean()),
               mean_Q_minus_MC_t_lt_400=float((Q[:, early] - G[:, early]).mean()),
               mean_abs_Q_minus_bootstrapped_all_t=float(np.abs(Q - B).mean()),
               Q_at_t499=float(Q[:, -1].mean()), MC_at_t499=float(G[:, -1].mean()),
               mean_Q=float(Q.mean()))
    print("V2", res)
    json.dump(res, open(f"{TESTS}/v2_q_vs_mc.json", "w"), indent=1)
    t = np.arange(L)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(t, Q.mean(0), color="#4C72B0", lw=2, label=r"$Q(s_t,a_t)$ (network)")
    ax.fill_between(t, Q.min(0), Q.max(0), color="#4C72B0", alpha=0.2)
    ax.plot(t, G.mean(0), color="#C44E52", lw=2, label=r"Monte Carlo return $\sum_{k} \gamma^k r_{t+k}$ (stops at 500)")
    ax.plot(t, B.mean(0), color="#55A868", lw=1.5, ls="--",
            label=r"MC return + $\gamma^{500-t}\max_a Q(s_{500},a)$ (bootstrapped)")
    ax.axhline(20, color="gray", ls=":", lw=1, label=r"$1/(1-\gamma)$")
    ax.set_xlabel("time step t in the episode")
    ax.set_ylabel("value")
    ax.set_title(f"V2: Q vs Monte Carlo return, {n} greedy episodes (seed-0 network)")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{TESTS}/v2_q_vs_mc.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- V3
def v3_determinism():
    res = {}
    runs = []
    for k in range(2):
        out = f"{TESTS}/determinism_{k}"
        train(parse_args(["--game", "cartpole", "--seed", "11", "--episodes", "150", "--quiet", "--out", out,
                          "--torch-threads", "1"]))
        runs.append(read_train(out))
    cols = ["score", "q_mean", "q_probe", "loss"]
    res["identical_training_runs"] = {c: bool(np.array_equal(runs[0][c], runs[1][c], equal_nan=True)) for c in cols}
    # fixed start state, greedy policy, no randomness anywhere -> identical episodes
    net, _ = load_net(f"{MAIN}/s0/selected.pt")
    lengths = []
    env = make_env("cartpole")
    for i in range(5):
        env.reset(seed=i)
        env.unwrapped.state = np.zeros(4)
        o = np.zeros(4, np.float32)
        t, done, xs = 0, False, []
        while not done:
            with torch.no_grad():
                a = int(net(torch.tensor(o)[None, None]).argmax())
            o, _, te, tr, _ = env.step(a)
            xs.append(float(o[0]))
            t += 1
            done = te or tr
        lengths.append((t, round(sum(xs), 6)))
    res["fixed_start_greedy_episodes(length, sum_x)"] = lengths
    res["fixed_start_all_identical"] = len(set(lengths)) == 1
    # sticky randomness only from the start state: 500 test episodes of a solved net have std 0
    print("V3", res)
    json.dump(res, open(f"{TESTS}/v3_determinism.json", "w"), indent=1)


# --------------------------------------------------------------------------- V4
def v4_first_steps(gamma=0.95, n=10, seed=0):
    """Trace the first n steps of training with learning starting immediately (batch = whole buffer)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    agent = DQNAgent(MLP(4, 2, (128, 128)), 2, gamma, 1e-3, "cpu", use_target=True)
    agent.sync_target()
    buf = FrameReplayBuffer(1000, (4,), np.float32, 1, seed=seed)
    env = make_env("cartpole")
    o, _ = env.reset(seed=seed)
    buf.start_episode(o)
    rows = []
    W = [p.detach().numpy().copy() for p in agent.target.parameters()]

    def np_target_q(x):  # numpy forward of the target network: Linear-ReLU-Linear-ReLU-Linear
        h = np.maximum(x @ W[0].T + W[1], 0)
        h = np.maximum(h @ W[2].T + W[3], 0)
        return h @ W[4].T + W[5]

    for t in range(n):
        q = agent.q_values(o[None, None])[0]
        eps = 1.0 - t * (1.0 - 0.02) / 10_000
        explore = rng.random() < eps
        a = int(rng.integers(2)) if explore else int(q.argmax())
        o2, r, te, tr, _ = env.step(a)
        buf.add(a, r, te, o2, t + 1)
        # TD target for this transition: torch (agent) vs numpy by hand
        y_agent = float(agent.td_target(torch.tensor([r], dtype=torch.float32), torch.tensor(o2)[None, None],
                                        torch.tensor([float(te)]))[0])
        y_hand = r + gamma * (1 - te) * np_target_q(o2).max()
        # one gradient step on exactly this transition must move Q(s,a) towards y
        q_before = float(agent.q_values(o[None, None])[0, a])
        agent.update(dict(obs=o[None, None], act=np.array([a]), rew=np.array([r], np.float32),
                          next_obs=o2[None, None], terminated=np.array([te])))
        q_after = float(agent.q_values(o[None, None])[0, a])
        rows.append(dict(t=t, x=round(float(o[0]), 4), x_dot=round(float(o[1]), 4), theta=round(float(o[2]), 4),
                         theta_dot=round(float(o[3]), 4), Q_left=round(float(q[0]), 4), Q_right=round(float(q[1]), 4),
                         eps=round(eps, 5), explore=bool(explore), action=a, reward=r, terminated=bool(te),
                         y_agent=round(y_agent, 6), y_hand=round(float(y_hand), 6),
                         Q_sa_before=round(q_before, 5), Q_sa_after=round(q_after, 5),
                         moved_towards_target=bool(abs(y_agent - q_after) < abs(y_agent - q_before))))
        o = o2
    res = dict(rows=rows, max_abs_y_agent_minus_y_hand=max(abs(r["y_agent"] - r["y_hand"]) for r in rows),
               all_moved_towards_target=all(r["moved_towards_target"] for r in rows))
    print("V4 max |y_agent - y_hand| =", res["max_abs_y_agent_minus_y_hand"], "all moved towards target:",
          res["all_moved_towards_target"])
    json.dump(res, open(f"{TESTS}/v4_first_steps.json", "w"), indent=1)


# --------------------------------------------------------------------------- V5
def v5_failures(n=1000):
    res = {}
    for s in range(5):
        for c in ("best", "final", "selected"):
            net, _ = load_net(f"{MAIN}/s{s}/{c}.pt")
            env = make_env("cartpole")
            reasons = {"cart_position": 0, "pole_angle": 0, "survived_500": 0}
            for i in range(n):
                o, _ = env.reset(seed=9_000_000 + i)
                done = False
                while not done:
                    with torch.no_grad():
                        a = int(net(torch.tensor(o)[None, None]).argmax())
                    o, _, te, tr, _ = env.step(a)
                    done = te or tr
                if tr and not te:
                    reasons["survived_500"] += 1
                elif abs(o[0]) > 2.4:
                    reasons["cart_position"] += 1
                else:
                    reasons["pole_angle"] += 1
            res[f"s{s}/{c}"] = reasons
            print("V5", s, c, reasons)
    json.dump(res, open(f"{TESTS}/v5_failures.json", "w"), indent=1)


# --------------------------------------------------------------------------- V6
def v6_policy_maps(run=f"{MAIN}/s0"):
    snaps = [25, 100, 200, 400, 800]
    paths = [f"{run}/snapshots/ep{e:05d}.pt" for e in snaps] + [f"{run}/selected.pt"]
    th = np.linspace(-0.25, 0.25, 121)
    thd = np.linspace(-2.5, 2.5, 121)
    TH, THD = np.meshgrid(th, thd)
    grid = np.stack([np.zeros_like(TH), np.zeros_like(TH), TH, THD], -1).reshape(-1, 1, 4).astype(np.float32)
    # visited states of the final policy (for context)
    net_sel, ck_sel = load_net(paths[-1])
    env = make_env("cartpole")
    vis = []
    for i in range(5):
        o, _ = env.reset(seed=i)
        done = False
        while not done:
            with torch.no_grad():
                a = int(net_sel(torch.tensor(o)[None, None]).argmax())
            vis.append(o.copy())
            o, _, te, tr, _ = env.step(a)
            done = te or tr
    vis = np.array(vis)
    fig, axs = plt.subplots(1, len(paths), figsize=(3.1 * len(paths), 3.4), sharey=True)
    stats = {}
    probe = np.load(f"{run}/probe_states.npy").astype(np.float32)
    lim = 5.0   # shared colour scale (action gap in Q units)
    for ax, p in zip(axs, paths):
        net, ck = load_net(p)
        with torch.no_grad():
            q = net(torch.tensor(grid)).numpy()
            qv = net(torch.tensor(vis[:, None, :])).numpy()
        gap = (q[:, 1] - q[:, 0]).reshape(TH.shape)
        im = ax.pcolormesh(TH, THD, gap, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
        ax.contour(TH, THD, gap, levels=[0], colors="k", linewidths=1)
        ax.scatter(vis[:, 2], vis[:, 3], s=0.3, color="gold", alpha=0.4)
        ax.set_title(f"episode {ck.get('episode')}" + (" (selected)" if p.endswith("selected.pt") else ""), fontsize=9)
        ax.set_xlabel(r"pole angle $\theta$ (rad)")
        # physics check: push right (a=1) when the pole falls right: theta + 0.5 theta_dot > 0 (x = x_dot = 0).
        # Measured on the critical states, where the network has a clear preference (|gap| > 25% of its max).
        rule = (TH + 0.5 * THD) > 0
        crit = np.abs(gap) > 0.25 * np.abs(gap).max()
        gv = np.abs(qv[:, 1] - qv[:, 0])
        stats[str(ck.get("episode"))] = dict(
            agreement_all_grid=float(np.mean((gap > 0) == rule)),
            agreement_critical_states=float(np.mean(((gap > 0) == rule)[crit])),
            critical_fraction_of_grid=float(crit.mean()),
            median_abs_gap_visited_states=float(np.median(gv)),
            frac_visited_abs_gap_lt_0_1=float(np.mean(gv < 0.1)))
        # same check on the 1000 real probe states (early, mostly random play: includes near-failure states)
        with torch.no_grad():
            qp = net(torch.tensor(probe)).numpy()
        gp = qp[:, 1] - qp[:, 0]
        rule_p = (probe[:, 0, 2] + 0.5 * probe[:, 0, 3]) > 0
        crit_p = np.abs(gp) > 0.25 * np.abs(gp).max()
        stats[str(ck.get("episode"))].update(
            agreement_probe_states=float(np.mean((gp > 0) == rule_p)),
            agreement_probe_critical=float(np.mean(((gp > 0) == rule_p)[crit_p])),
            probe_critical_count=int(crit_p.sum()))
    axs[0].set_ylabel(r"pole angular velocity $\dot\theta$ (rad/s)")
    fig.colorbar(im, ax=axs, shrink=0.8, label="action gap Q(right) − Q(left)", extend="both")
    fig.suptitle("V6: greedy policy over (θ, θ̇) at x = ẋ = 0 during training (red: push right; black: decision "
                 "boundary; gold: states visited by the selected policy)", fontsize=9)
    fig.savefig(f"{TESTS}/v6_policy_maps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    for k, v in stats.items():
        print("V6 episode", k, {a: round(b, 3) for a, b in v.items()})
    json.dump(stats, open(f"{TESTS}/v6_policy_maps.json", "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(TESTS, exist_ok=True)
    which = sys.argv[1:] or ["v1", "v2", "v3", "v4", "v5", "v6"]
    for w in which:
        dict(v1=v1_ablations, v2=v2_q_vs_mc, v3=v3_determinism, v4=v4_first_steps, v5=v5_failures,
             v6=v6_policy_maps)[w]()
