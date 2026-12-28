#!/usr/bin/env bash
set -euo pipefail

echo "此旧入口已停用。请在 configs/tacfrs.yaml 的 deploy 段设置 num_arms 和右臂配置，再运行 start_pi05_frs.sh。" >&2
exit 2
