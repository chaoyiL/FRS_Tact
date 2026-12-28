#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd -- "${PACKAGE_ROOT}/../.." && pwd)"
PYTHON_BIN="${VLATOUCH_PYTHON:-${PACKAGE_ROOT}/.venv/bin/python}"
CONFIG="${VLATOUCH_CONFIG:-${PACKAGE_ROOT}/configs/deploy_insert.yaml}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    printf 'VLA-Touch Python is missing: %s\nRun: bash %s/scripts/setup_env.sh\n' "${PYTHON_BIN}" "${PACKAGE_ROOT}" >&2
    exit 127
fi
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}:${FRS_TACT_ROOT:-${PROJECT_ROOT}}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" -m deploy.vlatouch.remote_client --config "${CONFIG}" "$@"
