"""Model selection on validation seeds: evaluate every saved network of a run and keep the best.

    python dqn/select_checkpoint.py --run results/cartpole/main/s0 --episodes 100

Candidates: snapshots/ep*.pt, best.pt, final.pt. Each is rolled out greedily on --episodes validation
episodes with reset seeds 5_000_000 + i (disjoint from the training-time evaluation seeds 10_000_000+ and
from the final test seeds 2026 + i used by evaluate.py). The candidate with the highest mean (ties: lower
std, then later episode) is copied to selected.pt; all scores go to selection.json.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dqn.evaluate import load_net, rollout  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--eps", type=float, default=0.0)
    p.add_argument("--min-episode", type=int, default=0, help="ignore snapshots before this episode")
    p.add_argument("--n-envs", type=int, default=10)
    a = p.parse_args()
    torch.set_num_threads(1)
    cands = sorted(glob.glob(os.path.join(a.run, "snapshots", "ep*.pt")))
    cands += [os.path.join(a.run, f) for f in ("best.pt", "final.pt") if os.path.exists(os.path.join(a.run, f))]
    rows = []
    for c in cands:
        net, ck = load_net(c)
        if ck.get("episode", 0) < a.min_episode:
            continue
        r = rollout(net, ck["game"], a.episodes, a.eps, seed=5_000_000, n_envs=a.n_envs)
        s = np.array(r["scores"], float)
        rows.append(dict(ckpt=os.path.basename(c), episode=ck.get("episode"), mean=float(s.mean()),
                         std=float(s.std()), min=float(s.min())))
    best = max(rows, key=lambda r: (r["mean"], -r["std"], r["episode"] or 0))
    shutil.copy(os.path.join(a.run, "snapshots" if best["ckpt"].startswith("ep") else "", best["ckpt"]),
                os.path.join(a.run, "selected.pt"))
    with open(os.path.join(a.run, "selection.json"), "w") as f:
        json.dump(dict(selected=best, validation_episodes=a.episodes, candidates=rows), f, indent=1)
    print(f"{a.run}: selected {best['ckpt']} (episode {best['episode']}), validation mean {best['mean']:.2f} "
          f"std {best['std']:.2f} over {len(rows)} candidates")


if __name__ == "__main__":
    main()
