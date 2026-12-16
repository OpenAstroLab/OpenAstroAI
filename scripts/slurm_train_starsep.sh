#!/usr/bin/env bash
#SBATCH --job-name=openastroai-phase2-starsep
#SBATCH --partition=a,b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=openastroai_phase2_starsep_%j.log

set -euo pipefail

ENV_PY="${HOME}/astroai_env/bin/python"
REPO="${HOME}/astroai_work/OpenAstroAI"
CKPT="${HOME}/astroai_work/checkpoints/starsep_nafnet_phase2.pt"
TRAIN_REP="${HOME}/astroai_work/reports/phase2_starsep_train.json"
EVAL_REP="${HOME}/astroai_work/reports/phase2_starsep_eval.json"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${ENV_PY}" -m pytest -v "${REPO}/tests"
"${ENV_PY}" "${REPO}/scripts/train_starsep.py" \
  --preset base --steps 6000 --batch-size 16 --image-size 256 \
  --eval-every 500 --log-every 250 \
  --output "${CKPT}" --report "${TRAIN_REP}"
"${ENV_PY}" "${REPO}/scripts/eval_starsep.py" \
  --checkpoint "${CKPT}" --n-batches 8 --batch-size 8 --report "${EVAL_REP}"
