#!/usr/bin/env bash
# Run the existing VB3 server with VLA-Touch's 32-predicted / 8-executed cadence.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SERVER_ROOT="${VB3_SERVER_ROOT:-${HOME}/vb3_robot_server}"
PYTHON_BIN="${VB3_SERVER_PYTHON:-${SERVER_ROOT}/.venv/bin/python}"
ENTRYPOINT="${SERVER_ROOT}/deploy_scripts/bimanual_smolvla_online.py"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "VB3 server Python not found: ${PYTHON_BIN}" >&2
    echo "Set VB3_SERVER_ROOT or VB3_SERVER_PYTHON to the existing robot environment." >&2
    exit 127
fi
if [[ ! -f "${ENTRYPOINT}" ]]; then
    echo "VB3 server entrypoint not found: ${ENTRYPOINT}" >&2
    exit 2
fi

# Preserve the existing DECO server launcher's token-file and flag behavior.
arguments=("$@")
default_token_file="${VB3_TOKEN_FILE:-${SERVER_ROOT}/token_list.txt}"
needs_token=true
has_token_file=false
for argument in "$@"; do
    if [[ "${argument}" == "-h" || "${argument}" == "--help" ]]; then
        needs_token=false
    fi
    if [[ "${argument}" == "--token-file" || "${argument}" == --token-file=* ]]; then
        has_token_file=true
    fi
done

temporary_token_file=""
cleanup() {
    if [[ -n "${temporary_token_file}" ]]; then
        rm -f "${temporary_token_file}"
    fi
}
trap cleanup EXIT INT TERM

if [[ "${needs_token}" == true && "${has_token_file}" == false ]]; then
    if [[ -s "${default_token_file}" ]]; then
        arguments+=(--token-file "${default_token_file}")
    else
        if [[ -z "${VB_ROBOT_TOKEN:-}" ]]; then
            read -rsp "VB robot token: " VB_ROBOT_TOKEN
            echo
        fi
        if [[ -z "${VB_ROBOT_TOKEN}" ]]; then
            echo "VB robot token must not be empty" >&2
            exit 2
        fi
        temporary_token_file="$(mktemp "${TMPDIR:-/tmp}/vb3-vlatouch-token.XXXXXX")"
        chmod 600 "${temporary_token_file}"
        printf '%s\n' "${VB_ROBOT_TOKEN}" > "${temporary_token_file}"
        arguments+=(--token-file "${temporary_token_file}")
    fi
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="${SERVER_ROOT}:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VB3_SERVER_CONFIG_MODULE=deploy.vlatouch.server_config
cd "${SERVER_ROOT}"
echo "VLA-Touch server: vitac 224, 30 Hz, horizon 32, execute 8 actions per observation"
"${PYTHON_BIN}" "${ENTRYPOINT}" "${arguments[@]}"
