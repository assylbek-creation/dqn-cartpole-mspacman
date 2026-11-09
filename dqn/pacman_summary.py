"""Summary of all MsPacman runs: table (LaTeX + JSON) and comparison figure.

    python dqn/pacman_summary.py --runs results/mspacman/dqn_s0 results/mspacman/ddqn_s0 ... --ckpt final
    -> results/mspacman/summary/{summary.json, table.tex, curves.png}
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dqn.plots import moving_average, read_csv  # noqa: E402

OUT = "results/mspacman/summary"


def describe(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    name = "Double DQN" if cfg["double"] else "DQN"
    if cfg.get("lr_schedule"):
        name += ", lr decay"
    dev = "Mac (MPS)" if run.endswith("_mac") else ("Quest CPU" if run.endswith("_cpu") else "Quest GPU")
    return cfg, name, dev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--ckpt", default="final")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    for run in a.runs:
        cfg, name, dev = describe(run)
        d = read_csv(os.path.join(run, "train.csv"))
        ma = moving_average(d["score"])
        evp = os.path.join(run, f"eval_{a.ckpt}.json")
        ev = json.load(open(evp)) if os.path.exists(evp) else None
        rows.append(dict(run=os.path.basename(run), config=name, seed=cfg["seed"], device=dev,
                         episodes=int(d["episode"][-1]), steps=int(d["step"][-1]),
                         hours=float(d["time"][-1] / 3600), ma100_first=float(ma[99]), ma100_last=float(ma[-1]),
                         ma100_best=float(ma.max()), q_probe_last=float(d["q_probe"][-1]),
                         eval_mean=ev["mean"] if ev else None, eval_std=ev["std"] if ev else None,
                         eval_eps=ev["eps"] if ev else None, eval_n=ev["episodes"] if ev else None))
        lab = f"{name}, seed {cfg['seed']} ({dev})"
        axs[0].plot(d["episode"], ma, lw=1.3, label=lab)
        axs[1].plot(d["episode"], d["q_probe"], lw=1.3, label=lab)
    axs[0].set_title("MsPacman: 100-episode moving average of the training score")
    axs[0].set_ylabel("score")
    axs[1].set_title("MsPacman: mean max Q on the 1000 fixed probe states")
    axs[1].set_ylabel("max Q (clipped-reward units)")
    for ax in axs:
        ax.set_xlabel("training episode")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/curves.png", dpi=150)
    json.dump(rows, open(f"{OUT}/summary.json", "w"), indent=1)
    with open(f"{OUT}/table.tex", "w") as f:
        for r in rows:
            ev = f"${r['eval_mean']:.1f}\\pm{r['eval_std']:.1f}$" if r["eval_mean"] is not None else "--"
            f.write(f"\\texttt{{{r['run'].replace('_', chr(92) + '_')}}} & {r['config']} & {r['seed']} & {r['device']} & "
                    f"{r['episodes']} & {r['steps'] / 1e6:.2f}M & {r['hours']:.1f} & {r['ma100_first']:.0f} & "
                    f"{r['ma100_last']:.0f} & {r['ma100_best']:.0f} & {ev} \\\\\n")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
