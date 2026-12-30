#!/usr/bin/env bash
# 数据环境负责 Parquet 和分类头，部署环境负责 π0.5 的 JAX 特征提取。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${TRAIN_PYTHON:-$ROOT/.venv/bin/python}"
PI05_PYTHON="${PI05_PYTHON:-$ROOT/deploy/pi05/.venv/bin/python}"
OUTPUT="${READINESS_OUTPUT:-$ROOT/grasp_readiness/outputs}"
export PYTHONSAFEPATH=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/deploy/pi05/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
if [[ -d "$ROOT/.cache/openpi-cache" ]]; then
    export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$ROOT/.cache/openpi-cache}"
fi
mkdir -p "$OUTPUT"
observations="$(mktemp "$OUTPUT/observations.XXXXXX.npz")"
trap 'rm -f -- "$observations"' EXIT
"$PYTHON_BIN" -m grasp_readiness.prepare "$@" --output "$observations"
"$PI05_PYTHON" -m grasp_readiness.extract "$observations" "$OUTPUT/features.npz"
"$PYTHON_BIN" -m grasp_readiness.train --features "$OUTPUT/features.npz" --output "$OUTPUT"
