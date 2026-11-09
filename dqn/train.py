"""Train DQN on CartPole-v1 or ALE/MsPacman-v5.

    python dqn/train.py --game cartpole --seed 0 --out results/cartpole/main_s0
    python dqn/train.py --game mspacman --seed 0 --out results/mspacman/dqn_s0

Writes to --out: config.json, train.csv (one row per training episode), eval.csv (periodic greedy
evaluation), final.pt (last network), best.pt (best periodic evaluation), snapshots/ep*.pt.
"""
import argparse
import csv
import json
import os
import signal
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dqn.agent import DQNAgent, build_net, parse_schedule  # noqa: E402
from dqn.envs import GAMES, FrameStack, make_env, to_frame  # noqa: E402
from dqn.replay import FrameReplayBuffer  # noqa: E402

PRESETS = {
    "cartpole": dict(gamma=0.95, episodes=1200, lr=1e-3, lr_schedule="0:1,150000:0.01", buffer=1_000_000,
                     batch=128, learning_starts=1_000, train_freq=1, target_update=1, tau=0.005,
                     eps_schedule="0:1.0,10000:0.02", hidden="128,128", eval_every=10, eval_episodes=20,
                     snapshot_every=25, reward_clip=False, life_loss_terminal=False, probe_n=1000,
                     adam_eps=1e-8, eval_eps=0.0),
    "mspacman": dict(gamma=0.99, episodes=5000, lr=1e-4, lr_schedule=None, buffer=500_000, batch=32,
                     learning_starts=50_000, train_freq=4, target_update=10_000, tau=1.0,
                     eps_schedule="0:1.0,1000000:0.1,3000000:0.01", hidden="", eval_every=250,
                     eval_episodes=5, snapshot_every=500, reward_clip=True, life_loss_terminal=True,
                     probe_n=1000, adam_eps=1.5e-4, eval_eps=0.01),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--game", choices=list(GAMES), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int)
    p.add_argument("--gamma", type=float)
    p.add_argument("--lr", type=float)
    p.add_argument("--lr-schedule", help="piecewise lr multiplier, e.g. '0:1,2000000:0.1' (env steps)")
    p.add_argument("--buffer", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--learning-starts", type=int)
    p.add_argument("--train-freq", type=int)
    p.add_argument("--target-update", type=int, help="env steps between target syncs")
    p.add_argument("--tau", type=float, help="1 = hard copy; <1 = Polyak update every target-update steps")
    p.add_argument("--eps-schedule")
    p.add_argument("--hidden")
    p.add_argument("--loss", choices=["huber", "mse"], default="huber")
    p.add_argument("--double", action="store_true", help="Double DQN target")
    p.add_argument("--no-target", action="store_true", help="ablation: bootstrap from the online net")
    p.add_argument("--truncation-as-terminal", action="store_true",
                   help="ablation: treat time-limit truncation as a terminal state (wrong)")
    p.add_argument("--reward-scale", type=float, default=1.0, help="reward multiplier (tests)")
    p.add_argument("--reward-shift", type=float, default=0.0, help="reward offset (tests)")
    p.add_argument("--reward-clip", type=int, choices=[0, 1])
    p.add_argument("--life-loss-terminal", type=int, choices=[0, 1])
    p.add_argument("--eval-every", type=int)
    p.add_argument("--eval-episodes", type=int)
    p.add_argument("--eval-eps", type=float)
    p.add_argument("--snapshot-every", type=int)
    p.add_argument("--probe-n", type=int)
    p.add_argument("--adam-eps", type=float)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many env steps (0 = off)")
    p.add_argument("--max-hours", type=float, default=0.0)
    p.add_argument("--sticky", type=float, default=None, help="MsPacman repeat_action_probability")
    p.add_argument("--torch-threads", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)
    for k, v in PRESETS[a.game].items():
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    a.reward_clip, a.life_loss_terminal = bool(a.reward_clip), bool(a.life_loss_terminal)
    return a


def env_kwargs(args):
    if args.game == "mspacman" and args.sticky is not None:
        return dict(repeat_action_probability=args.sticky)
    return {}


def run_episodes(agent, game, n, eps, seed, kwargs=None, max_len=None):
    """Roll out n episodes with an eps-greedy policy; returns list of scores and lengths."""
    env = make_env(game, **(kwargs or {}))
    rng = np.random.default_rng(seed)
    stack = FrameStack(GAMES[game]["history"])
    scores, lengths = [], []
    for ep in range(n):
        obs, _ = env.reset(seed=seed + ep)
        s = stack.reset(to_frame(game, obs))
        total, t, done = 0.0, 0, False
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(agent.n_actions))
            else:
                a = int(agent.q_values(s[None])[0].argmax())
            obs, r, term, trunc, _ = env.step(a)
            s = stack.push(to_frame(game, obs))
            total += r
            t += 1
            done = term or trunc or (max_len is not None and t >= max_len)
        scores.append(total)
        lengths.append(t)
    env.close()
    return scores, lengths


def save_ckpt(path, agent, args, **extra):
    torch.save(dict(state_dict=agent.q.state_dict(), game=args.game, hidden=args.hidden, **extra), path)


def train(args):
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "snapshots"), exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto"
                          else args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    g = GAMES[args.game]

    env = make_env(args.game, **env_kwargs(args))
    hidden = tuple(int(x) for x in args.hidden.split(",")) if args.hidden else ()
    agent = DQNAgent(build_net(args.game, g["n_actions"], hidden), g["n_actions"], args.gamma, args.lr,
                     device, loss=args.loss, double=args.double, use_target=not args.no_target,
                     adam_eps=args.adam_eps)
    buf = FrameReplayBuffer(args.buffer, g["frame_shape"], g["frame_dtype"], g["history"], seed=args.seed)
    stack = FrameStack(g["history"])
    eps_fn = parse_schedule(args.eps_schedule)
    lr_fn = parse_schedule(args.lr_schedule) if args.lr_schedule else (lambda t: 1.0)

    f_train = open(os.path.join(args.out, "train.csv"), "w", newline="")
    cols = ["episode", "step", "length", "score", "train_return", "q_mean", "q_start", "q_max", "q_probe",
            "epsilon", "lr", "loss", "abs_td", "updates", "lives_lost", "truncated", "time"]
    w_train = csv.writer(f_train)
    w_train.writerow(cols)
    f_eval = open(os.path.join(args.out, "eval.csv"), "w", newline="")
    w_eval = csv.writer(f_eval)
    w_eval.writerow(["episode", "step", "mean", "std", "min", "max", "mean_length"])

    # Slurm sends SIGTERM before killing a job at its wall-time limit: finish the episode and save
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    probe = None
    best = -np.inf
    step = 0
    t0 = time.time()
    for ep in range(1, args.episodes + 1):
        obs, info = env.reset(seed=args.seed if ep == 1 else None)
        if ep == 1:
            env.action_space.seed(args.seed)
        frame = to_frame(args.game, obs)
        s = stack.reset(frame)
        buf.start_episode(frame)
        lives = info.get("lives", 0)
        score = train_ret = 0.0
        qmax_list, losses, tds = [], [], []
        lives_lost, length, done, trunc = 0, 0, False, False
        while not done:
            eps = eps_fn(step)
            q = agent.q_values(s[None])[0]
            qmax_list.append(float(q.max()))
            a = int(rng.integers(g["n_actions"])) if rng.random() < eps else int(q.argmax())
            obs, r, term, trunc, info = env.step(a)
            step += 1
            length += 1
            frame = to_frame(args.game, obs)
            s = stack.push(frame)
            score += r
            r_train = float(np.clip(r, -1, 1)) if args.reward_clip else float(r)
            r_train = r_train * args.reward_scale + args.reward_shift
            train_ret += r_train
            new_lives = info.get("lives", 0)
            life_lost = new_lives < lives
            lives_lost += int(life_lost)
            lives = new_lives
            term_learn = term or (args.life_loss_terminal and life_lost) or \
                (args.truncation_as_terminal and trunc)
            buf.add(a, r_train, term_learn, frame, step)
            done = term or trunc

            if step >= args.learning_starts and step % args.train_freq == 0:
                lr = args.lr * lr_fn(step)
                agent.set_lr(lr)
                loss, _, td = agent.update(buf.sample(args.batch))
                losses.append(loss)
                tds.append(float(td.abs().mean()))
            if step % args.target_update == 0:
                agent.sync_target(args.tau)
            if probe is None and step >= args.learning_starts:
                probe = buf.stack(buf.sample_indices(args.probe_n))
                np.save(os.path.join(args.out, "probe_states.npy"), probe)

        q_probe = float("nan")
        if probe is not None:
            q_probe = float(np.mean([agent.q_values(probe[i:i + 250]).max(1).mean()
                                     for i in range(0, len(probe), 250)]))
        row = [ep, step, length, score, train_ret, np.mean(qmax_list), qmax_list[0], np.max(qmax_list),
               q_probe, eps_fn(step), args.lr * lr_fn(step), np.mean(losses) if losses else np.nan,
               np.mean(tds) if tds else np.nan, agent.n_updates, lives_lost, int(trunc),
               round(time.time() - t0, 1)]
        w_train.writerow(row)

        if ep % args.eval_every == 0 and step >= args.learning_starts:
            sc, ln = run_episodes(agent, args.game, args.eval_episodes, args.eval_eps,
                                  seed=10_000_000 + ep * 100, kwargs=env_kwargs(args))
            w_eval.writerow([ep, step, np.mean(sc), np.std(sc), np.min(sc), np.max(sc), np.mean(ln)])
            f_eval.flush()
            if np.mean(sc) >= best:
                best = float(np.mean(sc))
                save_ckpt(os.path.join(args.out, "best.pt"), agent, args, episode=ep, step=step,
                          eval_mean=best)
        if ep % args.snapshot_every == 0:
            save_ckpt(os.path.join(args.out, "snapshots", f"ep{ep:05d}.pt"), agent, args, episode=ep,
                      step=step)
        if ep % (10 if args.game == "mspacman" else 25) == 0:
            f_train.flush()
            if not args.quiet:
                print(f"ep {ep} step {step} score {score:.0f} q_mean {row[5]:.2f} q_probe {q_probe:.2f} "
                      f"eps {row[9]:.3f} loss {row[11]:.4f} {time.time() - t0:.0f}s", flush=True)
        if (args.max_steps and step >= args.max_steps) or stop["flag"] or \
                (args.max_hours and time.time() - t0 > args.max_hours * 3600):
            print(f"stopping at episode {ep} (budget reached)", flush=True)
            break

    save_ckpt(os.path.join(args.out, "final.pt"), agent, args, episode=ep, step=step)
    f_train.close()
    f_eval.close()
    env.close()
    return agent


if __name__ == "__main__":
    train(parse_args())
