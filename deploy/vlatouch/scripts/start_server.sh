#!/usr/bin/env bash
# Convenience entrypoint; server configuration lives in vb3_robot_server.
set -euo pipefail

SERVER_ROOT="${VB3_SERVER_ROOT:-${HOME}/vb3_robot_server}"
exec bash "${SERVER_ROOT}/scripts/bimanual_vlatouch.sh" "$@"
