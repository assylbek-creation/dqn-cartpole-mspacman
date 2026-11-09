"""Summary of the 5 main CartPole seeds: table (LaTeX + JSON) and an all-seeds figure.

    python dqn/cartpole_summary.py      # -> results/cartpole/summary/
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dqn.plots import moving_average, read_csv  # noqa: E402

MAIN = "results/cartpole/main"
OUT = "results/cartpole/summary"


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for s in range(5):
        run = f"{MAIN}/s{s}"
        d = read_csv(f"{run}/train.csv")
        ev = {c: json.load(open(f"{run}/eval_{c}.json")) for c in ("selected", "best", "final")}
        sel = json.load(open(f"{run}/selection.json"))["selected"]
        ma = moving_average(d["score"])
        rows.append(dict(seed=s, selected_ckpt=sel["ckpt"], selected_episode=sel["episode"],
                         test_selected=(ev["selected"]["mean"], ev["selected"]["std"]),
                         n500_selected=int(np.sum(np.array(ev["selected"]["scores"]) == 500)),
                         test_best=(ev["best"]["mean"], ev["best"]["std"]), best_episode=ev["best"]["ckpt_episode"],
                         test_final=(ev["final"]["mean"], ev["final"]["std"]),
                         first_ma100_ge_475=int(np.argmax(ma >= 475)) + 1 if (ma >= 475).any() else None,
                         max_ma100=float(ma.max()), steps=int(d["step"][-1]),
                         q_visited_last100=float(d["q_mean"][-100:].mean()),
                         minutes=float(d["time"][-1] / 60)))
        axs[0].plot(d["episode"], ma, lw=1.2, label=f"seed {s}")
        axs[1].plot(d["episode"], d["q_probe"], lw=1.2, label=f"seed {s}")
    axs[0].axhline(500, color="gray", ls=":")
    axs[0].set_title("All 5 seeds: 100-episode moving average of the training reward")
    axs[0].set_xlabel("training episode")
    axs[0].set_ylabel("reward")
    axs[1].axhline(20, color="gray", ls=":", label=r"$1/(1-\gamma)$")
    axs[1].set_title("All 5 seeds: mean max Q on the fixed probe states")
    axs[1].set_xlabel("training episode")
    axs[1].set_ylabel("max Q")
    for a in axs:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/all_seeds.png", dpi=150)
    json.dump(rows, open(f"{OUT}/summary.json", "w"), indent=1)
    with open(f"{OUT}/table.tex", "w") as f:
        for r in rows:
            f.write(f"{r['seed']} & {r['selected_episode']} & ${r['test_selected'][0]:.2f}\\pm{r['test_selected'][1]:.2f}$ & "
                    f"{r['n500_selected']}/500 & {r['best_episode']} & ${r['test_best'][0]:.2f}\\pm{r['test_best'][1]:.2f}$ & "
                    f"${r['test_final'][0]:.2f}\\pm{r['test_final'][1]:.2f}$ & {r['max_ma100']:.1f} & "
                    f"{r['q_visited_last100']:.2f} \\\\\n")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
