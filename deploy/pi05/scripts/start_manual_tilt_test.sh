#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DEPLOY_ROOT="${ROOT}/deploy/pi05"
CONFIG="${DEPLOY_ROOT}/configs/test_manual_tilt.yaml"
exec bash "${DEPLOY_ROOT}/scripts/start_remote_client.sh" \
    --config "${CONFIG}" "$@" --mode pi05 --manual-tilt-only
