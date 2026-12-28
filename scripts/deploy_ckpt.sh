#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash scripts/deploy_ckpt.sh check|server|client <name> [extra flags]"
  echo "Names: act-inter-insert-01 act-inter-pick-01 state-insert-01 state-pick-01"
  echo "Optional overrides: VB3_SERVER_SCRIPT, VB3_TOKEN_FILE, VB_ROBOT_TOKEN."
}

fail_usage() {
  echo "$1" >&2
  usage >&2
  exit 2
}

(( $# >= 2 )) || fail_usage "An action and deployment name are required."
ACTION="$1"
NAME="$2"
shift 2

case "$ACTION" in
  check|server|client) ;;
  *) fail_usage "Unknown action: $ACTION" ;;
esac

case "$NAME" in
  act-inter-insert-01) PACKAGE=act_inter; MODE=single_arm ;;
  act-inter-pick-01) PACKAGE=act_inter; MODE=bimanual ;;
  state-insert-01) PACKAGE=state; MODE=single_arm ;;
  state-pick-01) PACKAGE=state; MODE=bimanual ;;
  *) fail_usage "Unknown deployment: $NAME" ;;
esac

if [[ "$ACTION" == check && $# -ne 0 ]]; then
  fail_usage "The check action takes no extra flags."
fi
for argument in "$@"; do
  case "$argument" in
    --config|--config=*) fail_usage "The deployment name selects the config; --config is not supported." ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
CONFIG="$REPO_ROOT/deployment_local/configs/$NAME.yaml"
CLIENT="$REPO_ROOT/deploy/baseline_${PACKAGE}/scripts/start_baseline_${PACKAGE}_${MODE}.sh"
SERVER_ROOT="$(dirname -- "$REPO_ROOT")/vb3_robot_server"
SERVER="${VB3_SERVER_SCRIPT:-$SERVER_ROOT/scripts/bimanual_baseline_pi05.sh}"

if [[ "$ACTION" == server ]]; then
  exec bash "$SERVER" --config "$CONFIG" "$@"
fi

export VB3_TOKEN_FILE="${VB3_TOKEN_FILE-$SERVER_ROOT/token_list.txt}"
if [[ "$ACTION" == client ]]; then
  exec bash "$CLIENT" --config "$CONFIG" "$@"
fi

# Both official --check paths validate configuration without starting hardware.
STATUS=0
bash "$CLIENT" --config "$CONFIG" --check || STATUS=$?
bash "$SERVER" --config "$CONFIG" --check || STATUS=$?
exit "$STATUS"
