"""四任务默认使用 TR-07-residual，支持残差消融、纯视觉和 Gate 对照。"""

import argparse
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from utils.tacfrs import TR_VARIANTS

from .deployment import check_deployment_config, configure_deployment_logging, prepare_deployment_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/tacfrs.yaml"
TASKS = ("T1", "T2", "T3", "T4")
DEFAULT_POLICY = "residual"
FRS_VERSIONS = {
    "residual": "TR-07-residual",
    "gate": "TR-07-gate",
    "shared": "shared-v1",
}
POLICIES = ("pi05", *FRS_VERSIONS)
FOUR_TASK_ABLATIONS = {"action_init", "state_only", "loss_no_alignment", "loss_no_endpoint"}
REFRESH_ABLATIONS = {"full_frozen": "frozen", "full_every_6": "every_6"}
ABLATIONS = sorted(TR_VARIANTS | FOUR_TASK_ABLATIONS | REFRESH_ABLATIONS.keys())


def load_task_config(
    path: Path,
    task: str,
    policy: str = DEFAULT_POLICY,
    ablation: str | None = None,
    *,
    use_10d: bool = False,
    source_checkpoint: Path | None = None,
    frs_checkpoint: Path | None = None,
    manual_tilt: bool = False,
    manual_tilt_only: bool = False,
) -> dict[str, Any]:
    """从统一配置选取任务。YAML 内资产相对配置文件，显式传入的权重相对工作目录。"""
    deploy = yaml.safe_load(path.read_bytes())["deploy"]
    if use_10d:
        if policy != "residual":
            raise ValueError("--10d 只支持 residual")
        deploy["output_dim_per_arm"] = 10
    return prepare_task_config(
        deploy, task, policy, ablation,
        source_checkpoint=source_checkpoint, frs_checkpoint=frs_checkpoint,
        manual_tilt=manual_tilt, manual_tilt_only=manual_tilt_only,
    )


def prepare_task_config(
    deploy: dict[str, Any],
    task: str,
    policy: str,
    ablation: str | None = None,
    *,
    source_checkpoint: Path | None = None,
    frs_checkpoint: Path | None = None,
    manual_tilt: bool = False,
    manual_tilt_only: bool = False,
) -> dict[str, Any]:
    """按任务和策略展开统一 YAML 的 deploy 段，保留原始任务表。"""
    if task not in TASKS or policy not in POLICIES:
        raise ValueError(f"未知任务或策略：{task} {policy}")
    if ablation is not None and (policy != "residual" or ablation not in ABLATIONS):
        raise ValueError("--ablation 只支持 residual 和已定义的消融名称")
    if policy == "pi05" and frs_checkpoint is not None:
        raise ValueError("纯视觉不能指定 --frs-checkpoint")

    config = deepcopy(deploy)
    tasks = config.pop("tasks")
    selected = tasks[task]
    config["num_arms"] = selected["num_arms"]
    if source_checkpoint is not None:
        source = str(source_checkpoint.expanduser().absolute())
    elif policy == "shared" and "shared_source_checkpoint" in selected:
        source = selected["shared_source_checkpoint"]
    else:
        source = selected["checkpoint"]
    config["checkpoint"] = source
    config["norm_stats"].update(dir=str(Path(source) / "assets"), asset_id=selected["asset_id"])
    config["observation"]["language_prompt"] = selected["language_prompt"]
    name = f"{task}_{policy}"
    if ablation:
        name += f"_{ablation}"

    control = config["control"]
    tr_frequency = control.pop("tr_frequency", control["control_frequency"])
    tilt = config.pop("manual_tilt", None)
    if manual_tilt or manual_tilt_only:
        if policy != "pi05" or selected["num_arms"] != 2 or config["task"] != 0:
            raise ValueError("手动倾转只支持 task=0 的双臂纯视觉任务")
        if not tilt:
            raise ValueError("缺少 deploy.manual_tilt")
        test_control = tilt.pop("test_control")
        if manual_tilt_only:
            control.update(test_control)
        config["manual_tilt"] = {**tilt, "enabled": True}
        name += "_tilt_only" if manual_tilt_only else "_tilt"
    elif config["task"] == 0 and policy != "shared":
        control["control_frequency"] = tr_frequency

    logging_config = config["logging"]
    logging_config["output_dir"] = str(Path(logging_config["output_dir"]) / name)
    if policy == "pi05":
        config.pop("frs")
        return prepare_deployment_config(config, "pi05")

    config["tr_version"] = FRS_VERSIONS[policy]
    config["tr_variant"] = ablation if ablation in TR_VARIANTS else "full"
    frs = config["frs"]
    if policy == "shared":
        frs.update(temporal_ensemble_coeff=None, max_normalized_residual_abs=None)
    if ablation:
        frs["tactile_refresh"] = REFRESH_ABLATIONS.get(ablation, "live")
    if frs_checkpoint is not None:
        checkpoint = frs_checkpoint.expanduser().absolute()
    elif policy == "shared":
        checkpoint = Path(tasks["shared_checkpoint"])
    elif policy == "residual" and config["output_dim_per_arm"] == 10:
        experiment = "full" if ablation is None or ablation in REFRESH_ABLATIONS else ablation
        if "residual_10d_root" not in selected or (task == "T1" and experiment not in FOUR_TASK_ABLATIONS | {"full"}):
            raise ValueError(f"{task} {experiment} 没有预设的 10 维残差权重，请指定 --frs-checkpoint")
        checkpoint = Path(selected["residual_10d_root"]) / experiment / "best"
    elif ablation in FOUR_TASK_ABLATIONS:
        # 两项损失消融的 tr_variant 都是 full，权重目录按实验名区分。
        checkpoint = Path(tasks["four_task_ablation_root"]) / task / ablation / "best"
    elif ablation:
        if "ablation_root" not in selected:
            raise ValueError(f"{task} 未配置消融 {ablation} 的权重目录 ablation_root")
        checkpoint = Path(selected["ablation_root"]) / config["tr_variant"]
    else:
        checkpoint = Path(tasks["tr07_root"]) / task / policy / "full" / "best"
    frs["checkpoint"] = str(checkpoint)
    return prepare_deployment_config(config, "frs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument(
        "policy", nargs="?", choices=POLICIES, default=DEFAULT_POLICY,
        help="默认 %(default)s（TR-07-residual）；gate 选择 TR-07-gate 对照。",
    )
    parser.add_argument("--10d", dest="use_10d", action="store_true", help="本次使用每臂 10 维的残差权重（T1、T3）")
    parser.add_argument(
        "--ablation", choices=ABLATIONS,
        help=f"四任务残差消融可选 {', '.join(sorted(FOUR_TASK_ABLATIONS))}，"
             "T3 另有 direct_residual、random_action_cond。10 维支持 full 和刷新实验",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="共享 tacfrs.yaml")
    parser.add_argument("--check", action="store_true", help="只检查配置和本地资产，不连接机器人")
    parser.add_argument("--max-iterations", type=int, help="最多执行的动作块数，0 表示连续运行")
    parser.add_argument("--source-checkpoint", type=Path, help="本次使用的 π0.5 权重目录")
    parser.add_argument("--frs-checkpoint", type=Path, help="本次使用的 FRS 权重目录")
    tilt = parser.add_mutually_exclusive_group()
    tilt.add_argument("--manual-tilt-only", action="store_true", help="只测试双臂倾转，不加载模型")
    tilt.add_argument("--manual-tilt", action="store_true", help="双臂纯视觉推理期间允许手动接管倾转")
    args = parser.parse_args()
    if args.max_iterations is not None and args.max_iterations < 0:
        parser.error("--max-iterations 必须为非负整数")
    path = args.config.expanduser().resolve()
    mode = "pi05" if args.policy == "pi05" else "frs"
    try:
        config = load_task_config(
            path, args.task, args.policy, args.ablation, use_10d=args.use_10d,
            source_checkpoint=args.source_checkpoint, frs_checkpoint=args.frs_checkpoint,
            manual_tilt=args.manual_tilt, manual_tilt_only=args.manual_tilt_only,
        )
    except (ValueError, KeyError, OSError, yaml.YAMLError) as error:
        parser.error(f"{path}: {error}")
    print(f"[startup] config={path} task={args.task} policy={args.policy} ablation={args.ablation}")
    print(f"[startup] checkpoint={config['checkpoint']} asset_id={config['norm_stats']['asset_id']}")
    if mode == "frs":
        frs = config["frs"]
        print(f"[startup] frs_checkpoint={frs['checkpoint']} reverse_steps={frs['reverse_steps']} "
              f"tactile_refresh={frs.get('tactile_refresh', 'live')}")
    if args.manual_tilt_only:
        print("[startup] manual_tilt_only=true")
    if args.check:
        try:
            check_deployment_config(config, path, mode, manual_tilt_only=args.manual_tilt_only)
        except FileNotFoundError as error:
            parser.error(str(error))
        return

    configure_deployment_logging()
    if not args.manual_tilt_only:
        # 两种客户端都在导入 JAX 前设置缓存，保留操作者显式设置。
        os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(PROJECT_ROOT / ".cache/jax-pi05"))
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.1")
    if mode == "pi05":
        from .pi05_client import run_config

        run_config(config, path, args.max_iterations, manual_tilt_only=args.manual_tilt_only)
    else:
        from .remote_client import run_config

        run_config(config, path, args.max_iterations)


if __name__ == "__main__":
    main()
