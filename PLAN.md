# Plan / requirement checklist (due 2026-11-11 23:59)

Grading: implementation 20 · plots & discussion 20 · performance 20 · edge cases & tests 30 · formatting 10.

## Requirements
- [x] DQN with a neural network, a replay buffer and a target network (Huber loss, lr / ε schedulers allowed)
- [x] CartPole-v1, γ = 0.95, solves the task (500 steps)
- [ ] ALE/MsPacman-v5, γ = 0.99, 9 actions, given `preprocess_observation`, shows learning over 4000–6000 episodes
- [ ] For both games: (i) max Q vs training episode; (ii) episode reward + 100-episode moving average;
      (iii) 500-episode rollout of the trained net: histogram, mean, std
- [ ] For each part: edge cases (what and how handled), validation tests with quantitative evidence,
      instructions for running every test
- [x] At least one non-standard plot (not "age of tuples in the replay buffer")
- [x] Discussion: what would you do with 3 more months
- [ ] Report PDF: GitHub username, repo name, link to the **public** repo, how to run, labeled plots, all answers
- [x] Single GPU for MsPacman (Quest `gengpu`)
- [ ] Repo made public before submission

## Steps
0. Repo + Quest env (GPU torch) — ROM check, GPU check
1. DQN core + exact-Q* toy-MDP test
2. MsPacman: CNN, 4-frame stack, smoke test / throughput, launch 2–3 configs on gengpu ASAP
3. CartPole: training, seeds, plots (i)–(iii); tests (Q → 1/(1−γ), γ sweep, reward shift, no-target /
   no-replay ablations, truncation-as-terminal ablation, Q vs Monte Carlo return, first 10 steps);
   non-standard plot
4. MsPacman: best run → plots (i)–(iii); tests (vs random agent, Q vs MC return, Q before life loss,
   action distribution, preprocessing, first 10 steps); non-standard plot
5. LaTeX report, README with commands, make repo public, PDF to Canvas
