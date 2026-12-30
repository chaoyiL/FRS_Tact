#!/usr/bin/env bash
# 两种启动器共用的解释器和令牌选择。由调用方设置 ROOT、DEPLOY_ROOT、MODE。
if [[ "${MODE}" == pi05 ]]; then
    MODE_PYTHON="${PI05_PYTHON:-}"
else
    MODE_PYTHON="${PI05_FRS_PYTHON:-}"
fi
if [[ -n "${MODE_PYTHON}" ]]; then
    PYTHON_BIN="${MODE_PYTHON}"
elif [[ -n "${VB3_PYTHON:-}" ]]; then
    PYTHON_BIN="${VB3_PYTHON}"
elif [[ -x "${DEPLOY_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${DEPLOY_ROOT}/.venv/bin/python"
else
    PYTHON_BIN="python3"
fi

TOKEN_FILE="${VB3_TOKEN_FILE:-${ROOT}/../vb3_robot_server/token_list.txt}"
token_source="environment:VB_ROBOT_TOKEN"
if [[ -z "${VB_ROBOT_TOKEN:-}" ]]; then
    [[ -r "${TOKEN_FILE}" ]] || {
        echo "VB_ROBOT_TOKEN is unset and token file is not readable: ${TOKEN_FILE}" >&2
        exit 2
    }
    while IFS= read -r candidate || [[ -n "${candidate}" ]]; do
        candidate="${candidate#"${candidate%%[![:space:]]*}"}"
        candidate="${candidate%"${candidate##*[![:space:]]}"}"
        if [[ -n "${candidate}" && "${candidate}" != \#* ]]; then
            export VB_ROBOT_TOKEN="${candidate}"
            break
        fi
    done <"${TOKEN_FILE}"
    [[ -n "${VB_ROBOT_TOKEN:-}" ]] || { echo "Token file is empty: ${TOKEN_FILE}" >&2; exit 2; }
    token_source="file:${TOKEN_FILE}"
fi
