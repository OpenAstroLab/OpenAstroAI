#!/usr/bin/env bash
#SBATCH --job-name=openastroai-phase05
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=openastroai_phase05_%j.log

set -euo pipefail

ENV_PY="${HOME}/astroai_env/bin/python"
REPO="${HOME}/astroai_work/OpenAstroAI"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${ENV_PY}" -m pytest -v "${REPO}/tests"
"${ENV_PY}" "${REPO}/scripts/bench_phase0_gpu.py" --psf-mode wave_optics --n-wavelengths 3 --image-size 512 --batch-size 32 --warmup 5 --iters 50
"${ENV_PY}" "${REPO}/scripts/bench_phase0_gpu.py" --psf-mode wave_optics --n-wavelengths 3 --image-size 512 --batch-size 64 --warmup 5 --iters 50
