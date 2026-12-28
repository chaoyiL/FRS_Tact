#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${PROJECT_ROOT}/env_path"
PREVIOUS_ENV_FILE="${PROJECT_ROOT}/environment_paths.sh"
LEGACY_ENV_FILE="${PROJECT_ROOT}/.env.frs"
if [[ ! -f "${ENV_FILE}" ]]; then
    if [[ -f "${PREVIOUS_ENV_FILE}" ]]; then
        ENV_FILE="${PREVIOUS_ENV_FILE}"
    elif [[ -f "${LEGACY_ENV_FILE}" ]]; then
        ENV_FILE="${LEGACY_ENV_FILE}"
    fi
fi
DATA_TOOL_PYTHON_OVERRIDE="${DATA_TOOL_PYTHON:-}"

if [[ "${PROJECT_ROOT}" == /workspace/* ]]; then
    DEFAULT_SMOLVLA_DATA_PYTHON="${FRS_WORKSPACE_ROOT:-/workspace}/venvs/smolvla_torch/bin/python"
else
    DEFAULT_SMOLVLA_DATA_PYTHON="${PROJECT_ROOT}/.venv-smolvla-torch/bin/python"
fi

if [[ -f "${ENV_FILE}" ]]; then
    # 读取 setup_env.sh 写入的各项目解释器路径；下面会显式选择一个可执行环境，
    # 不再依赖全局 UV_PROJECT_ENVIRONMENT 猜测当前项目。
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
fi

resolve_data_python() {
    local candidate=""
    if [[ -n "${DATA_TOOL_PYTHON_OVERRIDE}" ]]; then
        if [[ -x "${DATA_TOOL_PYTHON_OVERRIDE}" ]]; then
            printf '%s\n' "${DATA_TOOL_PYTHON_OVERRIDE}"
            return 0
        fi
        echo "警告: DATA_TOOL_PYTHON 不可执行，尝试其他 Python 3.12 环境: ${DATA_TOOL_PYTHON_OVERRIDE}" >&2
    fi
    # 转换器包含 Python 3.12 语法，禁止回退到 Pi0.5 的 Python 3.11 环境。
    for candidate in \
        "${DATA_TOOL_PYTHON:-}" \
        "${SMOLVLA_TORCH_PYTHON:-}" \
        "${DEFAULT_SMOLVLA_DATA_PYTHON}" \
        "${FRS_PYTHON:-}" \
        "${PROJECT_ROOT}/.venv/bin/python"
    do
        if [[ -n "${candidate}" && -x "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    echo "找不到可用的 Python 3.12 LeRobot 数据工具环境。Pi0.5 FRS 请先执行: bash ${PROJECT_ROOT}/scripts/setup_env.sh --pi05_frs_train" >&2
    return 1
}

DATA_PYTHON="$(resolve_data_python)"
DATA_HF="$(dirname -- "${DATA_PYTHON}")/hf"

# ===================== 配置区域 =====================
HF_NAMESPACE="KaiyueChen"
# Hub 下载、LeRobot 缓存和 v3.0 转换结果统一使用同一个命名空间。
LEROBOT_NAMESPACE="${LEROBOT_NAMESPACE:-${HF_NAMESPACE}}"
if [[ "${PROJECT_ROOT}" == /workspace/* ]]; then
    DEFAULT_WORKSPACE_ROOT="/workspace"
else
    DEFAULT_WORKSPACE_ROOT="${PROJECT_ROOT}/.cache"
fi
WORKSPACE_ROOT="${WORKSPACE_ROOT:-${FRS_WORKSPACE_ROOT:-${DEFAULT_WORKSPACE_ROOT}}}"
# 让脚本内的 Hub、Transformers 和 LeRobot 下载统一使用 workspace 缓存。
export HF_HOME="${FRS_HF_HOME:-${WORKSPACE_ROOT}/huggingface}"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets_arrow"
export HF_LEROBOT_HOME="${HF_HOME}/lerobot"
export TMPDIR="${FRS_TMPDIR:-${WORKSPACE_ROOT}/tmp}"
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${HF_LEROBOT_HOME}" "${TMPDIR}"
# 原始 Hugging Face snapshot、转换工作目录和最终 v3.0 数据都放在 workspace。
HF_DATASET_CACHE_DIR="${HF_DATASET_CACHE_DIR:-${WORKSPACE_ROOT}/huggingface/datasets}"
REQUESTED_DATASETS=()
SMOLVLA_VISUAL_ONLY=0
MODEL_REPO=""
MODEL_REVISION="main"
MODEL_LOCAL_DIR=""
MODEL_INCLUDES=()
MODEL_MAX_WORKERS=3
REQUESTED_CACHE_DIR=""
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    while (( $# > 0 )); do
        case "$1" in
            --model)
                [[ $# -ge 2 ]] || { echo "--model requires a repository name" >&2; exit 2; }
                MODEL_REPO="$2"
                shift 2
                ;;
            --revision)
                [[ $# -ge 2 ]] || { echo "--revision requires a revision" >&2; exit 2; }
                MODEL_REVISION="$2"
                shift 2
                ;;
            --local-dir)
                [[ $# -ge 2 ]] || { echo "--local-dir requires a path" >&2; exit 2; }
                MODEL_LOCAL_DIR="$2"
                shift 2
                ;;
            --include)
                [[ $# -ge 2 ]] || { echo "--include requires a pattern" >&2; exit 2; }
                MODEL_INCLUDES+=("$2")
                shift 2
                ;;
            --max-workers)
                [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || { echo "--max-workers requires a positive integer" >&2; exit 2; }
                MODEL_MAX_WORKERS="$2"
                shift 2
                ;;
            --dataset)
                [[ $# -ge 2 ]] || { echo "--dataset requires a repository name" >&2; exit 2; }
                REQUESTED_DATASETS+=("${2##*/}")
                shift 2
                ;;
            --insert_01)
                REQUESTED_DATASETS+=("insert_01")
                shift
                ;;
            --smolvla-visual-only)
                SMOLVLA_VISUAL_ONLY=1
                shift
                ;;
            --cache-dir)
                [[ $# -ge 2 ]] || { echo "--cache-dir requires a path" >&2; exit 2; }
                HF_DATASET_CACHE_DIR="$2"
                REQUESTED_CACHE_DIR="$2"
                shift 2
                ;;
            -h|--help)
                cat <<'EOF'
Usage: bash scripts/download_data.sh [--dataset NAME | --insert_01]... [--smolvla-visual-only] [--cache-dir PATH]
       bash scripts/download_data.sh --model REPO --local-dir PATH [--revision REV] [--include PATTERN]... [--max-workers N] [--cache-dir PATH]

Without --dataset, downloads the datasets enabled in the DATASETS list.
--insert_01 is a shortcut for --dataset insert_01.
--smolvla-visual-only keeps only camera0 and camera1 plus non-visual fields.
This is the only supported training-dataset download and v2.1 -> v3.0 path.

Model mode reuses the configured Python and hf downloader without dataset conversion.
REPO may be namespace/name or a name under KaiyueChen. Revision defaults to main.
Downloads show progress, preserve partial files and retry failures up to three times.
Repeat the same command after interruption to resume. No --force-download is used.
Use a new --local-dir and --cache-dir for an independent replacement download.
EOF
                exit 0
                ;;
            *)
                echo "Unknown argument: $1" >&2
                exit 2
                ;;
        esac
    done
    if [[ -n "$MODEL_REPO" ]]; then
        if (( ${#REQUESTED_DATASETS[@]} > 0 || SMOLVLA_VISUAL_ONLY != 0 )); then
            echo "--model cannot be combined with dataset options" >&2
            exit 2
        fi
        [[ -n "$MODEL_LOCAL_DIR" ]] || { echo "--model requires --local-dir" >&2; exit 2; }
    elif [[ -n "$MODEL_LOCAL_DIR" || "$MODEL_REVISION" != main || ${#MODEL_INCLUDES[@]} -gt 0 || "$MODEL_MAX_WORKERS" != 3 ]]; then
        echo "--revision, --local-dir, --include and --max-workers require --model" >&2
        exit 2
    fi
fi
# ====================================================

DATASETS=(
    # white_smash_01
    # white_smash_03
    # white_smash_04
    # white_smash_05
    # white_smash_06
    # white_smash_07
    # yellow_smash_01
    # yellow_smash_02
    # yellow_smash_03
    # yellow_smash_05
    # yellow_smash_06
    # yellow_smash_07
    # black_smash_01
    # black_smash_02
    # black_smash_03
    # black_smash_04
    # black_smash_06
    # black_smash_07
    # tactile_test_02
    # tactile_test_05
    # pick_tube_01
    # pick_tube_02
    # pick_tube_03
    # pick_tube_04
    # pick_tube_05
    # pick_tube_06
    # pick_cube_01
    # pick_cube_02
    # pick_cube_03
    # pick_cube_fix
    # two_tubes_01
    # two_tubes_02
    # two_tubes_03
    # two_tubes_04
    # two_tubes_05
    # insert_01
    # insert_02
)
if (( ${#REQUESTED_DATASETS[@]} > 0 )); then
    DATASETS=("${REQUESTED_DATASETS[@]}")
fi

log() {
    # 打到 stderr，避免被 $(...) 命令替换吞掉
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >&2
}

load_lerobot_config() {
    LEROBOT_CACHE_DIR="${HF_LEROBOT_HOME:-${WORKSPACE_ROOT}/huggingface/lerobot}/${LEROBOT_NAMESPACE}"
    V30_CONVERT_ROOT="${V30_CONVERT_ROOT:-${WORKSPACE_ROOT}/lerobot_v30}"
    V30_CONVERT_WORK_ROOT="${V30_CONVERT_WORK_ROOT:-${WORKSPACE_ROOT}/lerobot_v30_work}"
}

check_deps() {
    if [[ ! -x "${DATA_PYTHON}" ]]; then
        echo "=========================================="
        echo " 数据工具 Python 不可执行：${DATA_PYTHON}"
        echo " 请执行: bash ${PROJECT_ROOT}/scripts/setup_env.sh --pi05_frs_train"
        echo "=========================================="
        exit 1
    fi

    if ! "${DATA_PYTHON}" -c 'import sys; raise SystemExit(sys.version_info < (3, 12))'; then
        echo "数据转换必须使用 Python 3.12，当前解释器为: ${DATA_PYTHON}" >&2
        exit 1
    fi

    if [[ ! -x "${DATA_HF}" ]] || ! "${DATA_HF}" version &>/dev/null; then
        echo "=========================================="
        echo " 数据工具环境中未检测到 hf 命令：${DATA_HF}"
        echo " 请执行: bash ${PROJECT_ROOT}/scripts/setup_env.sh --pi05_frs_train"
        echo ""
        echo " 安装后如需登录，请执行:"
        echo "   ${DATA_HF} auth login"
        echo "=========================================="
        exit 1
    fi

    # Model downloads need only the shared Python/hf environment.
    if [[ -n "$MODEL_REPO" ]]; then
        return 0
    fi

    if ! "${DATA_PYTHON}" -c "import jsonlines; import torch; import lerobot.datasets.v30.convert_dataset_v21_to_v30" &>/dev/null; then
        echo "=========================================="
        echo " 数据工具环境缺少 LeRobot 数据转换依赖（包括 CPU PyTorch）。"
        echo " 请重新执行: bash ${PROJECT_ROOT}/scripts/setup_env.sh --pi05_frs_train"
        echo "=========================================="
        exit 1
    fi
}

get_dataset_version() {
    local dataset_dir="$1"
    local info_json="${dataset_dir}/meta/info.json"

    if [[ ! -f "$info_json" ]]; then
        echo "unknown"
        return 0
    fi

    "${DATA_PYTHON}" - "$info_json" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    info = json.load(f)
print(info.get("codebase_version", "unknown"))
PY
}

create_lerobot_symlink() {
    local dataset_name="$1"
    local source_dir="$2"
    local link_path="${LEROBOT_CACHE_DIR}/${dataset_name}"
    local source_abs

    if [[ -z "$source_dir" || "$source_dir" == *$'\n'* ]]; then
        log "错误: 软链接源路径非法: ${source_dir@Q}"
        return 1
    fi
    if [[ ! -e "$source_dir" ]]; then
        log "错误: 软链接源不存在: ${source_dir}"
        return 1
    fi

    source_abs="$(realpath "$source_dir")"

    mkdir -p "$LEROBOT_CACHE_DIR"

    if [[ -L "$link_path" ]]; then
        rm -f "$link_path"
    elif [[ -e "$link_path" ]]; then
        log "警告: 目标已存在且不是软链接，跳过: $link_path"
        return 0
    fi

    ln -s "$source_abs" "$link_path"
    log "已创建软链接 ${link_path} -> ${source_abs}"
}

get_snapshot_dir() {
    local dataset_name="$1"
    local repo_cache_dir="${HF_DATASET_CACHE_DIR}/datasets--${HF_NAMESPACE//\//--}--${dataset_name}"
    local snapshots_dir="${repo_cache_dir}/snapshots"
    local latest_snapshot=""

    if [[ ! -d "$snapshots_dir" ]]; then
        echo ""
        return 0
    fi

    latest_snapshot="$(ls -1dt "${snapshots_dir}"/* 2>/dev/null | head -n 1 || true)"
    echo "$latest_snapshot"
}

get_v30_dataset_dir() {
    local dataset_name="$1"
    echo "${V30_CONVERT_ROOT}/${LEROBOT_NAMESPACE}/${dataset_name}"
}

get_v30_work_dataset_dir() {
    local dataset_name="$1"
    echo "${V30_CONVERT_WORK_ROOT}/${LEROBOT_NAMESPACE}/${dataset_name}"
}

canonicalize_v30_action_key() {
    local dataset_dir="$1"
    log "检查 v3.0 动作字段（actions -> action）: ${dataset_dir}"
    "${DATA_PYTHON}" "${PROJECT_ROOT}/tools/canonicalize_lerobot_action_key.py" \
        "${dataset_dir}" >&2
}

verify_v30_action_key() {
    local dataset_dir="$1"
    log "验证 v3.0 动作字段已在转换时写为 action: ${dataset_dir}"
    "${DATA_PYTHON}" "${PROJECT_ROOT}/tools/canonicalize_lerobot_action_key.py" \
        --check "${dataset_dir}" >&2
}

project_smolvla_visual_only() {
    local dataset_dir="$1"
    if (( SMOLVLA_VISUAL_ONLY == 0 )); then
        return 0
    fi
    log "Projecting SmolVLA visual-only data (camera0 + camera1): ${dataset_dir}"
    "${DATA_PYTHON}" "${PROJECT_ROOT}/tools/project_lerobot_v30_visual.py" \
        "${dataset_dir}" \
        --keep-visual-key observation.images.camera0 \
        --keep-visual-key observation.images.camera1 >&2
}

get_hf_repo_cache_dir() {
    local dataset_name="$1"
    echo "${HF_DATASET_CACHE_DIR}/datasets--${HF_NAMESPACE//\//--}--${dataset_name}"
}

# 搬迁成功后清理转换残留（工作目录 / _old / _v30）
cleanup_local_convert_work() {
    local dataset_name="$1"
    local work_dir
    local old_backup
    local leftover_v30
    local ns_dir
    local before_kb=""
    local after_kb=""

    work_dir="$(get_v30_work_dataset_dir "$dataset_name")"
    old_backup="${V30_CONVERT_WORK_ROOT}/${LEROBOT_NAMESPACE}/${dataset_name}_old"
    leftover_v30="${V30_CONVERT_WORK_ROOT}/${LEROBOT_NAMESPACE}/${dataset_name}_v30"
    ns_dir="${V30_CONVERT_WORK_ROOT}/${LEROBOT_NAMESPACE}"

    before_kb="$(df -Pk "$V30_CONVERT_WORK_ROOT" 2>/dev/null | awk 'NR==2{print $4}')"

    log "清理转换残留:"
    for p in "$work_dir" "$old_backup" "$leftover_v30"; do
        if [[ -e "$p" || -L "$p" ]]; then
            log "  删除: ${p}"
            rm -rf "$p"
        fi
    done

    # 命名空间目录若已空则一并去掉
    if [[ -d "$ns_dir" ]] && [[ -z "$(ls -A "$ns_dir" 2>/dev/null)" ]]; then
        rmdir "$ns_dir" 2>/dev/null || true
    fi
    if [[ -d "$V30_CONVERT_WORK_ROOT" ]] && [[ -z "$(ls -A "$V30_CONVERT_WORK_ROOT" 2>/dev/null)" ]]; then
        rmdir "$V30_CONVERT_WORK_ROOT" 2>/dev/null || true
    fi

    after_kb="$(df -Pk "$WORKSPACE_ROOT" 2>/dev/null | awk 'NR==2{print $4}')"
    if [[ -n "$before_kb" && -n "$after_kb" && "$after_kb" -ge "$before_kb" ]]; then
        log "转换残留清理完成，可用空间约 $((after_kb / 1024 / 1024))G（清理前约 $((before_kb / 1024 / 1024))G）"
    else
        log "转换残留清理完成"
    fi
}

# 按文件拷贝到最终目录：单文件超时则杀进程重试，支持中断后续传
rsync_to_workspace_resilient() {
    local src_dir="$1"
    local dst_dir="$2"
    local timeout_sec="${3:-120}"
    local retries="${4:-3}"
    local rel=""
    local src_file=""
    local dst_file=""
    local attempt=0
    local n_total=0
    local n_done=0

    mkdir -p "$dst_dir"
    mapfile -t files < <(cd "$src_dir" && find . -type f | sed 's|^\./||' | sort)
    n_total=${#files[@]}
    log "开始按文件 rsync 到 workspace（共 ${n_total} 个，单文件超时 ${timeout_sec}s，重试 ${retries} 次）"

    for rel in "${files[@]}"; do
        src_file="${src_dir}/${rel}"
        dst_file="${dst_dir}/${rel}"
        mkdir -p "$(dirname "$dst_file")"

        # 已存在且大小一致则跳过（支持断点续传）
        if [[ -f "$dst_file" ]] && [[ "$(stat -c%s "$dst_file")" == "$(stat -c%s "$src_file")" ]]; then
            n_done=$((n_done + 1))
            continue
        fi

        attempt=0
        while true; do
            attempt=$((attempt + 1))
            rm -f "$dst_file"
            if timeout "${timeout_sec}s" rsync -a --partial "$src_file" "$dst_file"; then
                if [[ -f "$dst_file" ]] && [[ "$(stat -c%s "$dst_file")" == "$(stat -c%s "$src_file")" ]]; then
                    break
                fi
                log "警告: ${rel} 拷贝后大小不一致，重试 (${attempt}/${retries})"
            else
                log "警告: ${rel} 拷贝超时/失败，重试 (${attempt}/${retries})"
                # 杀掉可能残留的卡住 rsync
                pkill -9 -f "rsync -a --partial ${src_file}" 2>/dev/null || true
                rm -f "$dst_file"
            fi
            if [[ "$attempt" -ge "$retries" ]]; then
                log "错误: ${rel} 连续 ${retries} 次失败，中止搬迁（已完成 ${n_done}/${n_total}）"
                return 1
            fi
            sleep 2
        done

        n_done=$((n_done + 1))
        if (( n_done % 10 == 0 || n_done == n_total )); then
            log "搬迁进度: ${n_done}/${n_total}"
        fi
    done

    # 同步空目录结构（若有）
    (cd "$src_dir" && find . -type d | sed 's|^\./||') | while read -r d; do
        [[ -z "$d" || "$d" == "." ]] && continue
        mkdir -p "${dst_dir}/${d}"
    done

    log "按文件 rsync 完成: ${n_done}/${n_total}"
}

# 转换成功后：先删 workspace 旧版，再把 v3.0 放到最终目录，避免长期保留双份数据
promote_v30_to_workspace() {
    local dataset_name="$1"
    local work_dir
    local final_dir
    local hf_cache_dir
    work_dir="$(get_v30_work_dataset_dir "$dataset_name")"
    final_dir="$(get_v30_dataset_dir "$dataset_name")"
    hf_cache_dir="$(get_hf_repo_cache_dir "$dataset_name")"

    # 1) 确认本地工作目录已是独立的 v3.0（不再依赖 snapshot 软链）
    if [[ -L "$work_dir" ]]; then
        log "错误: 工作目录仍是软链，不能删除 workspace 旧版: ${work_dir}"
        return 1
    fi
    if [[ "$(get_dataset_version "$work_dir")" != "v3.0" ]]; then
        log "错误: 工作目录不是 v3.0，拒绝删旧搬迁: ${work_dir}"
        return 1
    fi

    # 先链到本地，保证即使搬迁失败也能训练
    create_lerobot_symlink "$dataset_name" "$work_dir"

    # 2) 删除 workspace 上的旧版本（HF 下载缓存）；最终目录若完整 v3 则跳过搬迁
    if [[ -e "$hf_cache_dir" ]]; then
        log "删除 workspace 旧版 HF cache: ${hf_cache_dir}"
        rm -rf "$hf_cache_dir"
    fi
    rm -rf "${final_dir}_old" "${final_dir}_v30" "${final_dir}_xfer" 2>/dev/null || true

    if [[ -d "$final_dir" && ! -L "$final_dir" && "$(get_dataset_version "$final_dir")" == "v3.0" ]]; then
        log "workspace 最终目录已是 v3.0，跳过搬迁: ${final_dir}"
        create_lerobot_symlink "$dataset_name" "$final_dir"
        cleanup_local_convert_work "$dataset_name"
        return 0
    fi

    if ! command -v rsync &>/dev/null; then
        log "错误: 未找到 rsync"
        return 1
    fi
    if ! command -v timeout &>/dev/null; then
        log "错误: 未找到 timeout（coreutils）"
        return 1
    fi

    # 3) 按文件拷到最终目录（可续传）；成功后再切软链、清理转换目录
    local xfer_dir="${final_dir}_xfer"
    mkdir -p "$(dirname "$final_dir")"
    log "将 v3.0 按文件搬迁到 workspace:"
    log "  ${work_dir}/ -> ${xfer_dir}/"
    if ! rsync_to_workspace_resilient "$work_dir" "$xfer_dir" 180 3; then
        log "错误: 搬迁失败。本地 v3.0 仍保留，软链仍指向: ${work_dir}"
        return 1
    fi

    if [[ "$(get_dataset_version "$xfer_dir")" != "v3.0" ]]; then
        log "错误: 搬迁后版本异常: ${xfer_dir}"
        return 1
    fi

    rm -rf "$final_dir"
    mv "$xfer_dir" "$final_dir"
    create_lerobot_symlink "$dataset_name" "$final_dir"

    # 搬迁成功后清理本地硬盘上的转换产物
    cleanup_local_convert_work "$dataset_name"
    log "已搬迁到最终目录: ${final_dir}"
}

link_snapshot_for_convert() {
    local snapshot_dir="$1"
    local target_dir="$2"
    local snapshot_abs

    snapshot_abs="$(realpath "$snapshot_dir")"
    mkdir -p "$(dirname "$target_dir")"
    rm -rf "$target_dir"
    # 不整包复制：软链到 HF snapshot，转换脚本读这里、把 v3.0 写到旁路目录
    ln -s "$snapshot_abs" "$target_dir"
}

# 检查 snapshot 内 parquet 是否完整；返回损坏文件列表（每行一个绝对路径）
find_corrupt_parquets() {
    local dataset_dir="$1"
    "${DATA_PYTHON}" - "$dataset_dir" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
bad = []
for path in sorted((root / "data").glob("*/*.parquet")):
    try:
        size = path.stat().st_size
        if size < 8:
            bad.append(path.resolve())
            continue
        with open(path, "rb") as f:
            head = f.read(4)
            f.seek(-4, 2)
            tail = f.read(4)
        if head != b"PAR1" or tail != b"PAR1":
            bad.append(path.resolve())
    except OSError:
        bad.append(path.resolve())
for p in bad:
    print(p)
PY
}

repair_corrupt_parquets() {
    local dataset_name="$1"
    local snapshot_dir="$2"
    local repo_id="${HF_NAMESPACE}/${dataset_name}"
    local bad_files=()
    local blob_path=""
    local rel_path=""
    local line=""

    mapfile -t bad_files < <(find_corrupt_parquets "$snapshot_dir" || true)
    if [[ ${#bad_files[@]} -eq 0 ]]; then
        return 0
    fi

    log "发现 ${#bad_files[@]} 个损坏的 parquet（常见于下载中断），将删除后强制重下:"
    for line in "${bad_files[@]}"; do
        [[ -z "$line" ]] && continue
        log "  - ${line} ($(stat -c%s "$line" 2>/dev/null || echo '?') bytes)"
        blob_path="$(readlink -f "$line")"
        # 删 blob，让 hf download 重新拉取
        rm -f "$blob_path" "$line"
    done

    log "重新下载缺失文件: ${repo_id}"
    # stdout 重定向，避免污染外层 $(...) 路径捕获
    "${DATA_HF}" download "$repo_id" \
        --repo-type dataset \
        --cache-dir "$HF_DATASET_CACHE_DIR" >&2

    mapfile -t bad_files < <(find_corrupt_parquets "$snapshot_dir" || true)
    if [[ ${#bad_files[@]} -gt 0 ]]; then
        log "错误: 重下后仍有损坏 parquet:"
        printf '  %s\n' "${bad_files[@]}" >&2
        return 1
    fi
    log "损坏 parquet 已修复"
}

upgrade_dataset_to_v30() {
    local dataset_name="$1"
    local snapshot_dir="$2"
    local repo_id="${LEROBOT_NAMESPACE}/${dataset_name}"
    local final_dir
    local work_dir
    local old_backup
    local leftover_v30
    local version=""
    local avail_kb=""
    local -a converter_visual_args=()

    if (( SMOLVLA_VISUAL_ONLY == 1 )); then
        converter_visual_args=(
            --keep-visual-key=observation.images.camera0
            --keep-visual-key=observation.images.camera1
        )
    fi

    final_dir="$(get_v30_dataset_dir "$dataset_name")"
    work_dir="$(get_v30_work_dataset_dir "$dataset_name")"
    old_backup="${V30_CONVERT_WORK_ROOT}/${LEROBOT_NAMESPACE}/${dataset_name}_old"
    leftover_v30="${V30_CONVERT_WORK_ROOT}/${LEROBOT_NAMESPACE}/${dataset_name}_v30"

    # 最终目录已是真实 v3.0 则跳过
    if [[ -d "$final_dir" && ! -L "$final_dir" ]]; then
        version="$(get_dataset_version "$final_dir")"
        if [[ "$version" == "v3.0" ]]; then
            canonicalize_v30_action_key "$final_dir"
            project_smolvla_visual_only "$final_dir"
            log "本地已存在 v3.0 数据集，跳过升级: ${final_dir}"
            cleanup_local_convert_work "$dataset_name"
            UPGRADED_DATASET_DIR="$final_dir"
            return 0
        fi
    fi

    version="$(get_dataset_version "$snapshot_dir")"
    if [[ "$version" == "v3.0" ]]; then
        log "下载产物已是 v3.0，直接作为升级结果: ${snapshot_dir}"
        verify_v30_action_key "$snapshot_dir"
        project_smolvla_visual_only "$snapshot_dir"
        rm -rf "$old_backup" "$leftover_v30" "$work_dir"
        UPGRADED_DATASET_DIR="$snapshot_dir"
        return 0
    fi

    if [[ "$version" != "v2.1" ]]; then
        log "错误: 期望 v2.1 数据集以升级到 v3.0，实际版本为 '${version}': ${snapshot_dir}"
        return 1
    fi

    repair_corrupt_parquets "$dataset_name" "$snapshot_dir"

    # workspace 至少留约 50G，避免写到一半空间不足
    avail_kb="$(df -Pk "$V30_CONVERT_WORK_ROOT" 2>/dev/null | awk 'NR==2{print $4}')"
    if [[ -n "$avail_kb" && "$avail_kb" -lt 52428800 ]]; then
        log "警告: 转换工作盘可用空间约 $((avail_kb / 1024 / 1024))G，建议 >= 50G（目录: ${V30_CONVERT_WORK_ROOT}）"
    fi

    log "准备本地升级到 v3.0: ${repo_id}"
    log "  源 snapshot: ${snapshot_dir}"
    log "  转换工作目录: ${work_dir}"
    log "  最终目录: ${final_dir}"

    # 清理残留；在转换工作目录软链接入 snapshot，并在旁路目录写出 v3.0
    mkdir -p "${V30_CONVERT_WORK_ROOT}/${LEROBOT_NAMESPACE}"
    rm -rf "$old_backup" "$leftover_v30" "$work_dir"
    link_snapshot_for_convert "$snapshot_dir" "$work_dir"

    # 仅本地升级：指定 --root，跳过 hub 上 v3.0 检索；不上传
    # 显式指定转换工作目录，避免改写原始 Hub snapshot
    # convert 的 print 走 stderr，避免污染路径变量
    if ! "${DATA_PYTHON}" -m lerobot.datasets.v30.convert_dataset_v21_to_v30 \
        --repo-id="$repo_id" \
        --root="$work_dir" \
        --push-to-hub=false \
        "${converter_visual_args[@]}" \
        --force-conversion >&2
    then
        log "错误: v2.1 → v3.0 转换失败（数据集仍是原来的 v2.1，并未升级成功）"
        rm -rf "$leftover_v30"
        if [[ -L "$work_dir" ]]; then
            rm -f "$work_dir"
        fi
        return 1
    fi

    # *_old 此时只是指向 snapshot 的软链，删掉不影响 HF cache
    if [[ -e "$old_backup" ]]; then
        log "删除旧版本入口: ${old_backup}"
        rm -rf "$old_backup"
    fi
    rm -rf "$leftover_v30"

    version="$(get_dataset_version "$work_dir")"
    if [[ "$version" != "v3.0" ]]; then
        log "错误: 转换命令已返回成功，但目录版本为 '${version}'（期望 v3.0）: ${work_dir}"
        return 1
    fi

    # 本仓库的转换器在首次写出 parquet 和 stats 时已经把 actions 规范为 action；
    # 此处只验证，不再对所有 parquet 做第二遍 rewrite。
    verify_v30_action_key "$work_dir"

    # 转换完成后删除旧版缓存，再放入 workspace 最终目录
    promote_v30_to_workspace "$dataset_name"

    version="$(get_dataset_version "$final_dir")"
    if [[ "$version" != "v3.0" ]]; then
        log "错误: 搬迁到最终目录后版本为 '${version}'（期望 v3.0）: ${final_dir}"
        return 1
    fi

    log "升级完成: ${final_dir} (v3.0)"
    UPGRADED_DATASET_DIR="$final_dir"
}

download_dataset() {
    local dataset_name="$1"
    local repo_id="${HF_NAMESPACE}/${dataset_name}"
    local snapshot_dir=""
    local upgraded_dir=""
    local final_dir=""
    local version=""

    final_dir="$(get_v30_dataset_dir "$dataset_name")"
    if [[ -d "$final_dir" && ! -L "$final_dir" ]]; then
        version="$(get_dataset_version "$final_dir")"
        if [[ "$version" == "v3.0" ]]; then
            canonicalize_v30_action_key "$final_dir"
            project_smolvla_visual_only "$final_dir"
            log "最终目录已是 v3.0，跳过下载与转换: ${final_dir}"
            create_lerobot_symlink "$dataset_name" "$final_dir"
            return 0
        fi
    fi

    log "开始下载 ${repo_id} (cache: ${HF_DATASET_CACHE_DIR})"

    "${DATA_HF}" download "$repo_id" \
        --repo-type dataset \
        --cache-dir "$HF_DATASET_CACHE_DIR" >&2

    snapshot_dir="$(get_snapshot_dir "$dataset_name")"
    if [[ -z "$snapshot_dir" ]]; then
        log "错误: 未找到 snapshot 目录，期望路径: ${HF_DATASET_CACHE_DIR}/datasets--${HF_NAMESPACE//\//--}--${dataset_name}/snapshots/*"
        return 1
    fi

    # 通过 UPGRADED_DATASET_DIR 传回路径，避免 $(...) 吞掉 convert/hf 的 stdout
    UPGRADED_DATASET_DIR=""
    upgrade_dataset_to_v30 "$dataset_name" "$snapshot_dir"
    upgraded_dir="${UPGRADED_DATASET_DIR}"
    if [[ -z "$upgraded_dir" || ! -e "$upgraded_dir" ]]; then
        log "错误: 升级后未得到有效目录"
        return 1
    fi
    project_smolvla_visual_only "$upgraded_dir"
    create_lerobot_symlink "$dataset_name" "$upgraded_dir"
    log "完成下载与升级 ${repo_id}"
}

download_model() {
    local repo_id="$MODEL_REPO"
    local hf_help=""
    local pattern=""
    local attempt=0
    local status=1
    local args=()
    [[ "$repo_id" == */* ]] || repo_id="${HF_NAMESPACE}/${repo_id}"

    if [[ -n "$REQUESTED_CACHE_DIR" ]]; then
        export HF_HUB_CACHE="$REQUESTED_CACHE_DIR"
    fi
    mkdir -p "$MODEL_LOCAL_DIR" "$HF_HUB_CACHE"
    # Current hf owns its human progress display; a forced value fights its setup.
    unset HF_HUB_DISABLE_PROGRESS_BARS
    export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
    export HF_HUB_ENABLE_HF_TRANSFER=0
    export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
    export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
    export PYTHONUNBUFFERED=1

    args=(download "$repo_id" --repo-type model --revision "$MODEL_REVISION"
          --local-dir "$MODEL_LOCAL_DIR"
          --max-workers "$MODEL_MAX_WORKERS")
    hf_help="$("${DATA_HF}" download --help)"
    if [[ "$hf_help" == *"--format"* ]]; then
        args+=(--format human)
        for pattern in "${MODEL_INCLUDES[@]}"; do
            args+=(--include "$pattern")
        done
    else
        export HF_HUB_DISABLE_PROGRESS_BARS=0
        if (( ${#MODEL_INCLUDES[@]} > 0 )); then
            # Older hf releases use one argparse list, newer releases repeat the flag.
            args+=(--include "${MODEL_INCLUDES[@]}")
        fi
    fi

    log "模型下载: $repo_id (revision: $MODEL_REVISION)"
    log "下载源: ${HF_ENDPOINT:-Hugging Face 默认地址}"
    log "下载工具: $DATA_HF"
    log "本地目录: $MODEL_LOCAL_DIR"
    log "Hub 缓存: $HF_HUB_CACHE"
    log "保留断点；中断后原样运行此命令即可续传。"
    trap 'log "下载已暂停，保留已下载文件和断点。"; exit 130' INT
    trap 'log "下载已终止，保留已下载文件和断点。"; exit 143' TERM
    for attempt in 1 2 3; do
        log "下载尝试 $attempt/3"
        if "${DATA_HF}" "${args[@]}"; then
            log "模型下载完成: $MODEL_LOCAL_DIR"
            return 0
        else
            status=$?
        fi
        if (( status == 130 || status == 143 )); then
            return "$status"
        fi
        if (( attempt < 3 )); then
            log "下载失败（退出码 $status），10 秒后从已有断点重试。"
            sleep 10
        fi
    done
    log "下载未完成；已有文件和断点已保留，可稍后重跑。"
    return "$status"
}

main() {
    cd "${PROJECT_ROOT}"
    check_deps
    if [[ -n "$MODEL_REPO" ]]; then
        download_model
        return
    fi
    load_lerobot_config
    mkdir -p "$HF_DATASET_CACHE_DIR"
    mkdir -p "$V30_CONVERT_ROOT"
    mkdir -p "$V30_CONVERT_WORK_ROOT"

    log "============================================"
    log "Hugging Face smash 数据集下载脚本启动"
    log "数据工具 Python: ${DATA_PYTHON} ($("${DATA_PYTHON}" -c 'import platform; print(platform.python_version())'))"
    log "workspace 根目录: ${WORKSPACE_ROOT}"
    log "HF_HOME: ${HF_HOME}"
    log "命名空间: ${HF_NAMESPACE}"
    log "HF dataset cache: ${HF_DATASET_CACHE_DIR}"
    log "LeRobot namespace: ${LEROBOT_NAMESPACE}"
    log "LeRobot 链接目录: ${LEROBOT_CACHE_DIR}"
    log "v3.0 最终目录: ${V30_CONVERT_ROOT}"
    log "v3.0 转换工作目录: ${V30_CONVERT_WORK_ROOT}"
    log "数据集数量: ${#DATASETS[@]}"
    log "============================================"
    if (( SMOLVLA_VISUAL_ONLY == 1 )); then
        log "SmolVLA visual-only projection: enabled (camera0 + camera1)"
    else
        log "SmolVLA visual-only projection: disabled"
    fi

    for dataset_name in "${DATASETS[@]}"; do
        download_dataset "$dataset_name"
    done

    log "全部数据集下载并升级完成"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
