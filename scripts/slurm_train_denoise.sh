#!/usr/bin/env bash
#SBATCH --job-name=openastroai-phase1-denoise
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:29:00
#SBATCH --output=openastroai_phase1_denoise_%j.log

set -euo pipefail

ENV_PY="${HOME}/astroai_env/bin/python"
REPO="${HOME}/astroai_work/OpenAstroAI"
CKPT="${HOME}/astroai_work/checkpoints/denoise_nafnet_phase1.pt"
TRAIN_REP="${HOME}/astroai_work/reports/phase1_denoise_train.json"
EVAL_REP="${HOME}/astroai_work/reports/phase1_denoise_eval.json"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${ENV_PY}" -m pytest -v "${REPO}/tests"
"${ENV_PY}" "${REPO}/scripts/train_denoise.py" \
  --preset base --steps 6000 --batch-size 16 --image-size 256 \
  --eval-every 500 --log-every 200 \
  --output "${CKPT}" --report "${TRAIN_REP}"
"${ENV_PY}" "${REPO}/scripts/eval_denoise.py" \
  --checkpoint "${CKPT}" --n-batches 8 --batch-size 8 --report "${EVAL_REP}"
