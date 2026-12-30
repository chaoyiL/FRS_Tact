#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PI05_ROOT="$ROOT/deploy/pi05"
PYTHON_BIN="${PI05_PYTHON:-$PI05_ROOT/.venv/bin/python}"
export PYTHONSAFEPATH=1 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
if [[ -z "${OPENPI_DATA_HOME:-}" && -d "$ROOT/.cache/openpi-cache" ]]; then
    export OPENPI_DATA_HOME="$ROOT/.cache/openpi-cache"
fi
export PYTHONPATH="$PI05_ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

offline=false
for arg in "$@"; do
    case "$arg" in
        --check|--replay|--replay=*|-h|--help) offline=true ;;
    esac
done
if [[ "$offline" == false && -z "${VB_ROBOT_TOKEN:-}" ]]; then
    file="${VB3_TOKEN_FILE:-$ROOT/../vb3_robot_server/token_list.txt}"
    if [[ -r "$file" ]]; then
        VB_ROBOT_TOKEN="$(awk '!/^[[:space:]]*(#|$)/ {sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+$/, ""); print; exit}' "$file")"
        export VB_ROBOT_TOKEN
    fi
fi
exec "$PYTHON_BIN" -m grasp_readiness.deploy "$@"
