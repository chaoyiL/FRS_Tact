"""由 π0.5 双腕与状态分类头控制夹爪交还时机。"""

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from deploy.pi05.bridge_client import RobotBridgeClient
from deploy.pi05.deployment import (
    DUAL_ARM_PROFILE,
    cleanup_deployment_resources,
    configure_deployment_logging,
    make_policy_config,
    make_server_config,
    optional_bool,
    prepare_observation,
    print_startup_summary,
    resolve_token,
    start_observation_saver,
)
from deploy.pi05.pi05_client import predict_robot_action_chunk
from deploy.pi05.run_task import DEFAULT_CONFIG, load_task_config

from . import CAMERA_KEYS
from .capture import LeftCapture
from .model import FEATURE_DIM, Classifier
from .rollout import ReadinessGate, _ReadinessPolicy, run_rollout

DEFAULT_CLASSIFIER = Path(__file__).resolve().parent / "outputs" / "best.pt"
DEFAULT_CAPTURE_DIR = Path("grasp_readiness/outputs/captures")


def _validate_t1(config):
    model = config["model"]
    if (config.get("task", 0) != 0 or config["observation"]["single_arm_mode"]
            or model["state_action_profile"] != DUAL_ARM_PROFILE or model["state_dim"] != 20):
        raise ValueError("grasp readiness 只支持 T1 双臂 20D 状态配置")


def load_readiness_config(path: Path, mode: str):
    """读取共享 T1 配置并应用分类器入口的控制要求。"""
    if mode not in ("pi05", "frs"):
        raise ValueError(f"unsupported readiness mode: {mode!r}")
    config = load_task_config(path, "T1", "pi05" if mode == "pi05" else "residual")
    _validate_t1(config)
    # 分类器独立接管夹爪，不能启用普通的手动放行开关。
    config["control"].pop("keep_gripper_open", None)
    if mode == "pi05":
        config["control"]["steps_per_inference"] = 1
    config["logging"]["output_dir"] = str(Path("grasp_readiness/outputs") / mode)
    return config


def replay(folder: Path, gate: ReadinessGate, policy, task: str) -> None:
    """用保存的双腕 JPEG 和状态离线提取特征并依次更新门控。"""
    steps = sorted(folder.glob("step_*"))
    if not steps:
        raise ValueError(f"no step_* observations in {folder}")
    for step in steps:
        observation = {"observation.state": np.load(step / "observation_state.npy", allow_pickle=False)}
        for key in CAMERA_KEYS.values():
            path = step / (key.replace(".", "_") + ".jpg")
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"cannot read {path}")
            observation[key] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        observation = prepare_observation(observation, state_dim=20, image_keys=policy.robot_image_keys)
        features = policy.extract_readiness_features(observation, task)
        scores = gate.observe(features)
        print(step.name, " ".join(f"{k}={v:.4f}" for k, v in scores.items()),
              "held=", sorted(gate.held_grippers))
        if not gate.held_grippers:
            break


def run_session(config, mode, *, policy, frs, gate, max_iterations, capture_dir=DEFAULT_CAPTURE_DIR):
    """只在显式实机入口调用。预热与最终观测均不进入就绪计数。"""
    _validate_t1(config)
    if policy.config.state_action_profile != DUAL_ARM_PROFILE or policy.config.state_dim != 20:
        raise ValueError("grasp readiness requires the dual-arm 20D T1 policy")
    conn = config["connection"]
    runtime = config["runtime"]
    timeout = float(conn.get("observation_timeout_s", 30.0))
    task = config["observation"]["language_prompt"]
    seed = int(config.get("seed", 0))
    steps = int(config.get("num_steps", 10))
    image_keys = tuple(policy.robot_image_keys)
    if frs is not None:
        image_keys = tuple(dict.fromkeys((*image_keys, *frs.tactile_keys)))
    bridge = saver = None
    try:
        bridge = RobotBridgeClient(
            address=str(conn["address"]), port=int(conn["port"]), token=resolve_token(conn),
            add_port=optional_bool(conn.get("add_port"), "connection.add_port"),
            retry_interval_s=float(conn.get("retry_interval_s", 1.0)),
            ping_interval_s=float(conn.get("ping_interval_s", 20.0)),
            ping_timeout_s=float(conn.get("ping_timeout_s", 20.0)),
        )
        bridge.send_config(make_server_config(config, mode=mode))
        saver = start_observation_saver(config.get("logging") or {}, image_keys)
        seq, raw = bridge.receive_observation(timeout=timeout)
        warmup = prepare_observation(raw, state_dim=policy.config.state_dim, image_keys=image_keys)
        if frs is not None:
            frs.reset_episode(warmup)
        for _ in range(int(runtime.get("warmup_runs", 1))):
            if frs is None:
                predict_robot_action_chunk(_ReadinessPolicy(policy, gate.warmup), warmup, task,
                                           seed=seed, num_steps=steps)
            else:
                # 走完整的请求路径，让首个 steer 的 JIT 编译在 START 前完成。
                # 仅本地推理，随后清除预热块、触觉历史与请求缓存。
                frs.begin_chunk(0, warmup, task, seed=seed, num_steps=steps)
                frs.steer_action(0, 0, warmup, 0)
                frs.end_chunk(0)
                gate.warmup(policy.extract_readiness_features(warmup, task))
                frs.reset_episode(warmup)
        if not runtime.get("auto_start", False):
            input("分类器已接管开爪，确认后按 Enter 向服务端发送 START… ")
        capture = LeftCapture(capture_dir, mode)
        with capture.listen():
            if frs is None:
                bridge.send_state("start")
            else:
                bridge.send_state("start", obs_seq=seq)
            run_rollout(
                bridge, policy, frs=frs, gate=gate, task=task, image_keys=image_keys,
                observation_timeout_s=timeout, action_ack_timeout_s=float(conn["action_ack_timeout_s"]),
                seed=seed, sample_steps=steps, max_iterations=max_iterations, saver=saver, capture=capture,
            )
        if frs is None and max_iterations:
            bridge.receive_observation(timeout=timeout)
    finally:
        cleanup_deployment_resources(bridge, saver)


def _load_policy(config, path, mode):
    import jax
    from deploy.pi05.policy import Pi05RemotePolicy

    policy_config = make_policy_config(config, path, relative_to_config=True)
    print_startup_summary(config, policy_config, mode=mode, backend=jax.default_backend(), devices=jax.devices())
    return Pi05RemotePolicy(policy_config)


def _load_policies(config, path, mode):
    policy = _load_policy(config, path, mode)
    if mode == "pi05":
        return policy, None

    from deploy.pi05.frs_config import (
        parse_gripper_hysteresis_config, parse_task1_motion_gain_config, parse_task_switch,
    )
    from deploy.pi05.frs_runtime import FRSRuntime
    from deploy.pi05.frs_spec import deployment_spec

    frs = FRSRuntime(
        config["frs"], spec=deployment_spec(config), config_path=path, policy=policy,
        source_sample_steps=int(config.get("num_steps", 10)),
        gripper_hysteresis=parse_gripper_hysteresis_config(config), task=parse_task_switch(config),
        task1_motion_gain=parse_task1_motion_gain_config(config),
    )
    return policy, frs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pi05", "frs"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="共享 tacfrs.yaml")
    parser.add_argument("--classifier", type=Path, default=DEFAULT_CLASSIFIER,
                        help="训练输出的 best.pt，默认 %(default)s")
    parser.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR,
                        help="实机部署按 c / n 采集的左腕正负样本目录，默认 %(default)s")
    parser.add_argument("--threshold", type=float, help="默认沿用权重中的阈值")
    parser.add_argument("--consecutive", type=int, default=2, help="每侧连续就绪观测次数")
    parser.add_argument("--max-iterations", type=int, help="动作块数，0 表示持续运行")
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--check", action="store_true", help="离线检查配置、模型资产路径和分类器")
    offline.add_argument("--replay", type=Path, help="对已保存的双腕图像和状态回放就绪判定")
    args = parser.parse_args(argv)
    path = args.config.expanduser().resolve()
    config = load_readiness_config(path, args.mode)
    if config.get("manual_tilt", {}).get("enabled"):
        parser.error("分类器入口不支持 manual_tilt")
    max_iterations = args.max_iterations
    if max_iterations is None:
        max_iterations = int(config["runtime"].get("max_iterations", 0))
    if max_iterations < 0 or int(config.get("num_steps", 10)) < 1:
        parser.error("max_iterations 应非负，num_steps 应为正")
    sides = ("left", "right")
    torch.set_num_threads(1)
    score = Classifier(args.classifier.expanduser())
    threshold = score.threshold if args.threshold is None else args.threshold
    gate = ReadinessGate(sides=sides, score=score, threshold=threshold, consecutive=args.consecutive)
    print(f"[readiness] mode={args.mode} config={path} classifier={args.classifier} "
          f"sides={sides} threshold={threshold} consecutive={args.consecutive} "
          f"steps_per_inference={config['control']['steps_per_inference']}")
    if args.replay:
        policy = _load_policy(config, path, args.mode)
        replay(args.replay.expanduser(), gate, policy, config["observation"]["language_prompt"])
        return
    if args.check:
        gate.warmup(np.zeros((2, FEATURE_DIM), dtype=np.float32))
        stats = config["norm_stats"]
        assets = [Path(config["checkpoint"]) / "params", Path(stats["dir"]) / stats["asset_id"] / "norm_stats.json"]
        if args.mode == "frs":
            assets.extend(Path(config["frs"][key]) for key in ("checkpoint", "tactile_encoder_checkpoint"))
        for asset in assets:
            if not (path.parent / asset).exists():
                raise FileNotFoundError(path.parent / asset)
        print("[readiness] 离线检查通过")
        return
    configure_deployment_logging()
    logging.getLogger("grasp_readiness.rollout").setLevel(logging.INFO)
    policy, frs = _load_policies(config, path, args.mode)
    run_session(config, args.mode, policy=policy, frs=frs, gate=gate, max_iterations=max_iterations,
                capture_dir=args.capture_dir.expanduser())


if __name__ == "__main__":
    main()
