#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PI05_DEPLOY_CONFIG="${PI05_DEPLOY_CONFIG:-${ROOT}/deploy/pi05/configs/deploy_pi05_frs_right_v3.yaml}"
exec bash "${ROOT}/deploy/pi05/scripts/start_pi05_frs.sh" "$@"
