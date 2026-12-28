#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export VLATOUCH_CONFIG="${VLATOUCH_CONFIG:-${PACKAGE_ROOT}/configs/deploy_two_tubes.yaml}"
exec bash "${PACKAGE_ROOT}/scripts/start.sh" "$@"
