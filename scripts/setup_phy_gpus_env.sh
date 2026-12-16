#!/usr/bin/env bash
# Setup isolated Conda environment ~/astroai_env on phy-gpus.
# NEVER modifies existing env310 or ps environments.
set -euo pipefail

ENV_PREFIX="${HOME}/astroai_env"
WORK_DIR="${HOME}/astroai_work"

mkdir -p "${WORK_DIR}"

if [[ ! -d "${ENV_PREFIX}" ]]; then
  /home/apps/anaconda3/bin/conda create -y -p "${ENV_PREFIX}" python=3.11
fi

"${ENV_PREFIX}/bin/python" -m pip install --upgrade pip
"${ENV_PREFIX}/bin/pip" install --index-url https://download.pytorch.org/whl/cu124 torch
"${ENV_PREFIX}/bin/pip" install cupy-cuda12x numpy scipy einops onnx pytest
"${ENV_PREFIX}/bin/pip" install --no-build-isolation --no-deps -e "${WORK_DIR}/ObsCU"
"${ENV_PREFIX}/bin/pip" install --no-build-isolation --no-deps -e "${WORK_DIR}/OpenAstroAI"

echo "=== phy-gpus astroai_env ready at ${ENV_PREFIX} ==="
