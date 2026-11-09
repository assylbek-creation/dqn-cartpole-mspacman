#!/bin/bash
# MsPacman DQN training on Quest, CPU fallback (no GPU). One array task = one line of pacman_configs.txt
# (<run name> <extra train.py arguments>). From the repository root:
#   sbatch slurm/pacman_train_cpu.sh
# Python env: $PYTHON, default ~/mlds_hw2/env (torch CUDA, gymnasium[atari], ale-py, numpy, matplotlib).
#SBATCH -A p30845
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 20:00:00
#SBATCH -J pacman_cpu
#SBATCH --array=1-3
#SBATCH -o logs/pacman_cpu_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="${PYTHON:-$HOME/mlds_hw2/env/bin/python}"
# fall back to the CUDA 12.6 build if the node's driver is too old for the default wheel
if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    PY="$HOME/mlds_hw2/env_cu126/bin/python"
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

read -r NAME ARGS < <(sed -n "${SLURM_ARRAY_TASK_ID}p" slurm/pacman_configs.txt)
echo "node $(hostname) task $SLURM_ARRAY_TASK_ID -> results/mspacman/${NAME}_cpu ($ARGS)"
# shellcheck disable=SC2086
"$PY" -u dqn/train.py --game mspacman --episodes 5000 --torch-threads 8 --max-hours "${MAX_HOURS:-19.5}" \
    --out "results/mspacman/${NAME}_cpu" $ARGS
