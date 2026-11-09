# MLDS 490 — Assignment 2: Deep Q-Network

DQN (neural network + replay buffer + target network; Huber loss, gradient clipping, ε and learning-rate
schedules, optional Double DQN) on

- **CartPole-v1**, γ = 0.95 — keep the pole up for 500 steps;
- **ALE/MsPacman-v5**, γ = 0.99, 9 actions — maximize the score from images (the assignment's 88×80
  preprocessing, 4 stacked frames).

The report is `report/report.pdf` (sources: `report/report.tex`). All commands below are run from the
repository root.

## Setup

```bash
python3.12 -m venv env && source env/bin/activate
pip install -r requirements.txt     # torch 2.14.1, gymnasium[atari] 1.4.0, ale-py 0.12.1, numpy, matplotlib, scipy
```

CartPole runs on a CPU in ~3 minutes. MsPacman needs a GPU (≈1.5 h on an H100 for 5000 episodes;
`--device mps` works on Apple silicon, ≈3 h).

## 1. Core checks (replay buffer, DQN on toy MDPs with known Q*)

```bash
python dqn/check_replay.py   # buffer vs brute-force reference + two broken "mutant" buffers that must fail (~5 s)
python dqn/toy_tests.py      # T1 chain (exact Q*), T2 time-limit corridor (fixed points), T3 overestimation (~2.5 min)
```

## 2. CartPole-v1

```bash
python dqn/train.py --game cartpole --seed 0 --out results/cartpole/main/s0          # train (~3 min)
python dqn/select_checkpoint.py --run results/cartpole/main/s0 --episodes 100 --min-episode 300   # validation seeds
python dqn/evaluate.py --ckpt results/cartpole/main/s0/selected.pt --episodes 500   # plot (iii): 500 test episodes
python dqn/plots.py --run results/cartpole/main/s0 --title "CartPole-v1 (seed 0)"   # plots (i) and (ii)
python dqn/cartpole_summary.py                                                       # all 5 seeds -> results/cartpole/summary/
```

Validation experiments V1–V6 (24 extra training runs, ~15 min with 10 processes, then the analysis):

```bash
xargs -P 10 -L 1 sh -c 'out=$0; python dqn/train.py --game cartpole --quiet "$@" --out $out' < scripts/cartpole_test_jobs.txt
python dqn/cartpole_tests.py            # or a subset: python dqn/cartpole_tests.py v2 v4
```

| test | what it does | how it validates |
|---|---|---|
| V1 | changes γ (0.9/0.95/0.99), reward (×2, −1 per step), removes the target network, shrinks replay to 128, treats truncation as terminal, Double DQN at γ=0.99 | learned Q vs closed-form prediction (1/(1−γ), 2/(1−γ), value from episode lengths, fixed point); performance vs expectation |
| V2 | Q(s_t,a_t) vs discounted Monte-Carlo return along 20 greedy episodes | agreement for t < 400; Q stays 20 at the time limit (bootstrap) while the MC return drops to 1 |
| V3 | trains twice with the same seed; fixed start state with the greedy policy | bit-identical curves; identical episodes |
| V4 | first 10 training steps traced | numpy TD targets from the target-net weights equal the agent's; each update moves Q(s,a) towards y |
| V5 | 1000 greedy episodes per network: why do failures end? | cart position vs pole angle |
| V6 | non-standard plot: action gap over (θ, θ̇) through training | agreement with "push towards the fall" on critical states |

## 3. MsPacman-v5

```bash
python dqn/train.py --game mspacman --seed 0 --out results/mspacman/dqn_s0            # DQN (GPU)
python dqn/train.py --game mspacman --seed 0 --double --out results/mspacman/ddqn_s0  # Double DQN
python dqn/train.py --game mspacman --seed 1 --device mps --out results/mspacman/dqn_s1_mac   # Apple GPU
sbatch slurm/pacman_train.sh        # Quest: the 3 configurations of slurm/pacman_configs.txt, 1 GPU each
python dqn/evaluate.py --ckpt results/mspacman/dqn_s0/final.pt --episodes 500 --eps 0.01 --n-envs 16   # plot (iii)
python dqn/plots.py --run results/mspacman/dqn_s0 --title "MsPacman-v5, DQN"                          # plots (i), (ii)
python dqn/pacman_summary.py --runs results/mspacman/{dqn_s0,ddqn_s0,dqn_s1_mac,ddqn_s1_mac,ddqn_lrdecay_s0} --ckpt final   # table
python dqn/pacman_tests.py --runs results/mspacman/{dqn_s0,ddqn_s0,dqn_s1_mac,ddqn_s1_mac,ddqn_lrdecay_s0}   # P1-P10 (~30 min)
# P5, P6, P9, P10 use the first run; P1-P4, P8 compare all runs; P7 needs no network
```

| test | what it does | how it validates |
|---|---|---|
| P1 | 500 episodes of a uniformly random policy and 20 of each constant action vs the trained nets | Welch t-test, Mann–Whitney U, effect size |
| P2 | first vs last 500 training episodes; Spearman ρ of score vs episode | learning trend is significant |
| P3 | Q(s,a) vs the clipped, life-loss-terminated discounted MC return on evaluation episodes | over/under-estimation per run (DQN vs Double DQN) |
| P4 | non-standard plot: max Q in a window around every life loss | Q should fall before a death and recover after the respawn |
| P5 | sticky actions off + greedy policy | deterministic game ⇒ identical scores (std 0) |
| P6 | evaluation ε = 0 / 0.01 / 0.05 / 0.2 | score should decrease with ε |
| P7 | preprocessing on 3000 real frames | value range, crop, colour collisions of the grey-scale map |
| P8 | greedy action distribution | uses the 9 actions non-trivially |
| P9 | non-standard plot: saliency |∂ max Q / ∂ input| | attention on Ms Pac-Man / ghosts / pellets, not on static walls |
| P10 | first 10 steps of an episode | frame stack at reset, Q, actions, rewards, lives |

`train.py` writes `config.json`, `train.csv` (per episode: score, length, three max-Q statistics, ε, lr, loss,
TD error, lives lost), `eval.csv`, `best.pt`, `final.pt` and snapshots; `python dqn/train.py -h` lists all flags
(defaults = the values used in the report).

## Layout

```
dqn/       replay.py (frame replay buffer), agent.py (networks, DQN update), envs.py (envs, preprocessing,
           frame stack), train.py, evaluate.py, plots.py, select_checkpoint.py, *_summary.py,
           check_replay.py, toy_tests.py, cartpole_tests.py, pacman_tests.py
scripts/   cartpole_test_jobs.txt (runs used by the CartPole validation tests)
slurm/     Quest job scripts (GPU training, CPU fallback)
results/   numbers, figures and the evaluated networks used in the report
report/    report.tex, numbers.tex (generated by make_numbers.py), report.pdf
```
