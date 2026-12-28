#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd -- "${TRAIN_ROOT}/../.." && pwd)"
if [[ $# != 1 ]]; then
    printf 'usage: bash %s EXPERIMENT_ROOT\n' "$0" >&2
    exit 2
fi
EXPERIMENT_ROOT="$(realpath -- "$1")"
# Reuse interpreter selection and private package setup from the main launcher.
source "${SCRIPT_DIR}/start_frs_pi05_train.sh"
mkdir -p "${EXPERIMENT_ROOT}/logs"
cd "${REPO_ROOT}"
for variant in full no_decode gt_endpoint external; do
    [[ -f "${EXPERIMENT_ROOT}/configs/${variant}.yaml" ]]
done

FRS_FOREGROUND=1 bash "${SCRIPT_DIR}/start_frs_pi05_train.sh" --ablation \
    "${EXPERIMENT_ROOT}/configs/full.yaml"
for variant in no_decode gt_endpoint; do
    "${TRAIN_PYTHON}" -m train.pi05_frs.tools.train_frs --ablation \
        --config "${EXPERIMENT_ROOT}/configs/${variant}.yaml" \
        2>&1 | tee -a "${EXPERIMENT_ROOT}/logs/${variant}.log"
done

# Export actual directories, so future best alias changes cannot change a result.
"${TRAIN_PYTHON}" - "${EXPERIMENT_ROOT}" <<'PY'
from pathlib import Path
import shutil
import sys
root = Path(sys.argv[1])
for variant in ('full', 'no_decode', 'gt_endpoint'):
    for snapshot in ('best',):
        source = (root / 'runs' / variant / snapshot).resolve(strict=True)
        shutil.copytree(source, root / 'exports' / variant / snapshot)
PY

"${TRAIN_PYTHON}" -m train.pi05_frs.tools.precompute_tactile_embeddings \
    --config "${EXPERIMENT_ROOT}/configs/external.yaml" \
    2>&1 | tee -a "${EXPERIMENT_ROOT}/logs/external_tactile.log"
"${TRAIN_PYTHON}" -m train.pi05_frs.tools.prepare_frs_pi05_cache \
    --config "${EXPERIMENT_ROOT}/configs/external.yaml" \
    2>&1 | tee -a "${EXPERIMENT_ROOT}/logs/external_vla.log"
"${TRAIN_PYTHON}" -m train.pi05_frs.tools.evaluate_single_hand_ablation \
    --experiment-root "${EXPERIMENT_ROOT}" --snapshot best \
    2>&1 | tee -a "${EXPERIMENT_ROOT}/logs/evaluate_best.log"
