#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DEPLOY_ROOT="${ROOT}/deploy/pi05"
CONFIG="${PI05_DEPLOY_CONFIG:-${PI05_FRS_DEPLOY_CONFIG:-${ROOT}/configs/tacfrs.yaml}}"
exec bash "${DEPLOY_ROOT}/scripts/start_remote_client.sh" \
    --config "${CONFIG}" "$@" --mode frs
