#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DEPLOY_ROOT="${ROOT}/deploy/pi05"
MODE="frs"
CONFIG=""
CHECK_ONLY=false
MANUAL_TILT_ONLY=false
MAX_ITERATIONS=""

usage() {
    cat <<'EOF'
Usage: bash deploy/pi05/scripts/start_remote_client.sh --config PATH [--mode pi05|frs] [--check] [--max-iterations N] [--manual-tilt-only]

  --manual-tilt-only  Test the manual trajectory without loading a model (pi05 mode only)

Environment overrides:
  VB_ROBOT_TOKEN    Robot authentication token
  VB3_TOKEN_FILE    Token file used when VB_ROBOT_TOKEN is unset
  PI05_PYTHON       Python executable for pi05 mode (highest priority)
  PI05_FRS_PYTHON   Python executable for frs mode (highest priority)
  VB3_PYTHON        Python executable fallback
  OPENPI_DATA_HOME  openpi checkpoint cache
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --check) CHECK_ONLY=true; shift ;;
        --manual-tilt-only) MANUAL_TILT_ONLY=true; shift ;;
        --mode)
            (( $# >= 2 )) || { echo "--mode requires a value" >&2; exit 2; }
            MODE="$2"; shift 2 ;;
        --config)
            (( $# >= 2 )) || { echo "--config requires a path" >&2; exit 2; }
            CONFIG="$2"; shift 2 ;;
        --max-iterations)
            (( $# >= 2 )) || { echo "--max-iterations requires a value" >&2; exit 2; }
            MAX_ITERATIONS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -n "${MAX_ITERATIONS}" && ! "${MAX_ITERATIONS}" =~ ^[0-9]+$ ]]; then
    echo "--max-iterations must be a non-negative integer" >&2
    exit 2
fi

case "${MODE}" in
    pi05)
        ENTRYPOINT="deploy.pi05.pi05_client"
        ;;
    frs) ;;
    *) echo "Unsupported mode: ${MODE}" >&2; exit 2 ;;
esac

if [[ "${MANUAL_TILT_ONLY}" == true && "${MODE}" != pi05 ]]; then
    echo "--manual-tilt-only requires --mode pi05" >&2
    exit 2
fi

[[ -n "${CONFIG}" ]] || { echo "--config is required" >&2; exit 2; }
[[ -r "${CONFIG}" ]] || { echo "Deployment config is not readable: ${CONFIG}" >&2; exit 2; }

if [[ "${MODE}" == frs ]]; then
    # 默认右臂插管，策略与权重由四任务入口统一选择。
    args=(T3 --config "$(realpath -- "${CONFIG}")")
    if [[ "${CHECK_ONLY}" == true ]]; then args+=(--check); fi
    if [[ -n "${MAX_ITERATIONS}" ]]; then args+=(--max-iterations "${MAX_ITERATIONS}"); fi
    exec bash "${DEPLOY_ROOT}/scripts/start_task.sh" "${args[@]}"
fi

source "${DEPLOY_ROOT}/scripts/client_env.sh"

if [[ "${CHECK_ONLY}" == true ]]; then
    echo "mode=${MODE}"
    echo "config=${CONFIG}"
    PYTHONSAFEPATH=1 PYTHONPATH="${DEPLOY_ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${PYTHON_BIN}" -c '
from pathlib import Path
import sys
from deploy.pi05.deployment import check_deployment_config, load_deployment_config
path, mode = Path(sys.argv[1]).resolve(), sys.argv[2]
check_deployment_config(load_deployment_config(path, mode), path, mode, manual_tilt_only=sys.argv[3] == "true")
' "${CONFIG}" "${MODE}" "${MANUAL_TILT_ONLY}"
    echo "token_source=${token_source}"
    echo "python=${PYTHON_BIN}"
    echo "entrypoint=${ENTRYPOINT}"
    echo "manual_tilt_only=${MANUAL_TILT_ONLY}"
    exit 0
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="${DEPLOY_ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
CONFIG_ABSOLUTE="$(cd "$(dirname "${CONFIG}")" && pwd)/$(basename "${CONFIG}")"
PYTHON_ARGS=(-m "${ENTRYPOINT}" --config "${CONFIG_ABSOLUTE}")
if [[ "${MANUAL_TILT_ONLY}" == true ]]; then
    PYTHON_ARGS+=(--manual-tilt-only)
fi
if [[ -n "${MAX_ITERATIONS}" ]]; then
    PYTHON_ARGS+=(--max-iterations "${MAX_ITERATIONS}")
fi
cd "${DEPLOY_ROOT}"
exec "${PYTHON_BIN}" "${PYTHON_ARGS[@]}"
