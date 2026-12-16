#!/bin/bash
#SBATCH --job-name=openastroai_deconv
#SBATCH --partition=a,b
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/phase3_deconv_%j.out

set -euo pipefail
export PATH="/home/user/hnhuang/astroai_env/bin:$PATH"
PY="/home/user/hnhuang/astroai_env/bin/python"

"$PY" scripts/train_deconv.py \
  --preset base \
  --steps 8000 \
  --batch-size 16 \
  --image-size 256 \
  --lr 6e-4 \
  --eval-every 1000 \
  --log-every 250 \
  --output ~/astroai_work/checkpoints/deconv_nafnet_phase3.pt \
  --report ~/astroai_work/reports/phase3_deconv_train.json

"$PY" scripts/eval_deconv.py \
  --checkpoint ~/astroai_work/checkpoints/deconv_nafnet_phase3.pt \
  --n-batches 8 \
  --batch-size 8 \
  --report ~/astroai_work/reports/phase3_deconv_eval.json
