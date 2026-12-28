#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_VERSION="${VLATOUCH_PYTHON_VERSION:-3.12}"
EXTRAS=()

usage() {
  printf '%s\n' "Usage: $0 [--test] [--python VERSION]"
  printf '%s\n' "Creates or updates only ${PROJECT_DIR}/.venv using uv sync."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --test) EXTRAS+=(--extra test); shift ;;
    --python)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      PYTHON_VERSION="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

# An activated Conda/venv or an inherited UV_PROJECT_ENVIRONMENT must not be modified.
exec env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT="${PROJECT_DIR}/.venv" \
  uv sync --project "${PROJECT_DIR}" --python "${PYTHON_VERSION}" "${EXTRAS[@]}"
