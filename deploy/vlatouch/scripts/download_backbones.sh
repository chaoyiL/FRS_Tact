#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${VLATOUCH_PYTHON:-${PROJECT_DIR}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf '%s\n' "Run ${PROJECT_DIR}/scripts/setup_env.sh first, or set VLATOUCH_PYTHON to a Python executable." >&2
  exit 1
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
# Use the mirror directly, avoiding inherited unsupported socks:// settings.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
# The mirror serves standard HTTP downloads; callers can explicitly enable Xet.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
exec "${PYTHON_BIN}" "${PROJECT_DIR}/tools/download_backbones.py" "$@"
