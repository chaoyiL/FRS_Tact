#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DEPLOY_ROOT="${ROOT}/deploy/pi05"
cd "${ROOT}"
if [[ "${2:-}" == pi05 ]]; then
    MODE_PYTHON="${PI05_PYTHON:-}"
else
    MODE_PYTHON="${PI05_FRS_PYTHON:-}"
fi
if [[ -n "${MODE_PYTHON}" ]]; then
    PYTHON_BIN="${MODE_PYTHON}"
elif [[ -n "${VB3_PYTHON:-}" ]]; then
    PYTHON_BIN="${VB3_PYTHON}"
elif [[ -x "${DEPLOY_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${DEPLOY_ROOT}/.venv/bin/python"
else
    PYTHON_BIN="python3"
fi

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$ROOT/.cache/openpi-cache}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export PYTHONUNBUFFERED=1 PYTHONSAFEPATH=1
export PYTHONPATH="${DEPLOY_ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" -m deploy.pi05.run_task "$@"
