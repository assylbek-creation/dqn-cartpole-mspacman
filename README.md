# MLDS 490 — Assignment 2: Deep Q-Network

DQN (neural network + replay buffer + target network) on

- **CartPole-v1**, γ = 0.95 — goal: keep the pole up for 500 steps;
- **ALE/MsPacman-v5**, γ = 0.99, 9 actions — goal: maximize the game score (image input, 88×80 preprocessing).

Training runs on the Quest cluster (Northwestern), MsPacman on a single GPU (`gengpu` partition).

> Work in progress — run instructions are added as the code lands. See `PLAN.md`.

## Setup

```bash
python3.12 -m venv env && source env/bin/activate
pip install -r requirements.txt
```

## Planned layout

```
dqn/       DQN core (networks, replay buffer, agent), cartpole.py, mspacman.py, evaluation, plots, tests
scripts/   helper scripts (benchmarks, job lists)
slurm/     Quest job scripts
results/   numbers and figures used in the report
report/    report sources (LaTeX) and the PDF
```
