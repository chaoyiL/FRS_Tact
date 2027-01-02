"""Deploy a plain JAX pi0.5 policy through VB robot action chunks."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .bridge_client import RobotBridgeClient
from .deployment import (
    SINGLE_RIGHT_ARM_PROFILE,
    ObservationSaver,
    cleanup_deployment_resources,
    make_policy_config,
    make_server_config,
    optional_bool,
    prepare_observation,
    prepare_wire_action,
    print_startup_summary,
    resolve_token,
    section,
    start_observation_saver,
    submit_observation,
)
from .operator_commands import OperatorCommands
from .right_arm_adapter import project_right_observation

LOGGER = logging.getLogger(__name__)


def _make_policy(policy_config: Any) -> Any:
    """Construct the JAX policy only for a real deployment run."""
    from .policy import Pi05RemotePolicy

    return Pi05RemotePolicy(policy_config)


def _jax_runtime() -> tuple[str, tuple[Any, ...]]:
    """Initialize JAX lazily after deployment logging has been configured."""
    import jax

    return jax.default_backend(), tuple(jax.devices())


def predict_robot_action_chunk(
    policy: Any,
    observation: Mapping[str, Any],
    task: str,
    *,
    seed: int,
    num_steps: int,
    trace: dict[str, Any] | None = None,
) -> np.ndarray:
    """返回机器人空间动作，可同时记录此次推理的原始预测和 Unix 秒时间戳。"""
    started = time.time()
    normalized = policy.predict_action_chunk(observation, task, seed=seed, num_steps=num_steps)
    expected_model = (1, policy.config.action_horizon, policy.config.action_dim)
    if normalized.shape != expected_model:
        raise ValueError(f"pi0.5 action must have shape {expected_model}, got {normalized.shape}")
    # 只搬运一次模型输出，保留模型的全部维度（含补齐维）。
    normalized = np.asarray(normalized[0], dtype=np.float32)
    action = np.asarray(policy.unnormalize_actions(normalized), dtype=np.float32)
    expected_robot = (policy.config.action_horizon, policy.config.robot_action_dim)
    if action.shape != expected_robot or not np.isfinite(action).all():
        raise ValueError(f"robot action must be finite with shape {expected_robot}, got {action.shape}")
    action = np.ascontiguousarray(action)
    if trace is not None:
        trace.update(
            version=1,
            kind="pi05_vision",
            prediction_source="direct_decode",
            vla_normalized=normalized,
            vla_action=action,
            inference_started_at=started,
            inference_finished_at=time.time(),
        )
    return action


def _prepare_policy_observation(
    raw_observation: Mapping[str, Any],
    policy: Any,
    image_keys: Sequence[str],
) -> dict[str, Any]:
    observation = (
        project_right_observation(raw_observation)
        if getattr(policy.config, "state_action_profile", None)
        == SINGLE_RIGHT_ARM_PROFILE
        else raw_observation
    )
    return prepare_observation(
        observation,
        state_dim=policy.config.state_dim,
        image_keys=image_keys,
    )


def run_vision_loop(
    bridge: RobotBridgeClient,
    policy: Any,
    *,
    task: str,
    image_keys: Sequence[str],
    observation_timeout_s: float,
    seed: int,
    sample_steps: int,
    max_iterations: int,
    saver: ObservationSaver | None,
    commands: OperatorCommands,
    manual_tilt: Any = None,
    manual_tilt_only: bool = False,
) -> bool:
    """Process vision chunks serially: receive observation, then send its full action."""
    completed = 0
    pending_tilt = False
    reported_done = False
    if manual_tilt_only and manual_tilt is None:
        raise ValueError("manual-tilt-only requires an enabled manual_tilt configuration")
    while max_iterations <= 0 or completed < max_iterations:
        obs_seq, raw_observation = bridge.receive_observation(timeout=observation_timeout_s)
        command = commands.poll()
        if command == "q":
            return True
        pending_tilt |= command == "t"
        # M 在推理中到达时，不放行已用旧观测规划的右腕动作。
        hold_right_arm = commands.hold_right_arm
        if manual_tilt is not None and pending_tilt and not manual_tilt.active:
            # The preceding action chunk has completed at this observation.
            manual_tilt.start(raw_observation)
            print(f"[manual-tilt] Taking over at obs_seq={obs_seq}; model inference disabled")
        if manual_tilt is not None and manual_tilt.active:
            action = manual_tilt.next_chunk(raw_observation)
            trace = {"version": 1, "kind": "pi05_manual_tilt"}
            if manual_tilt.done and not reported_done:
                print("[manual-tilt] Tilt and dwell complete; holding, no return motion. q + Enter to stop")
                reported_done = True
        elif manual_tilt_only:
            from .manual_tilt import hold_action_chunk

            action = hold_action_chunk(raw_observation, manual_tilt.config.action_horizon)
            trace = {"version": 1, "kind": "pi05_manual_hold"}
        else:
            observation = _prepare_policy_observation(raw_observation, policy, image_keys)
            trace = {}
            action = predict_robot_action_chunk(
                policy, observation, task, seed=seed, num_steps=sample_steps, trace=trace
            )
        # STOP received during inference must not be followed by another action.
        # A tilt request during inference waits for the next fresh observation.
        command = commands.poll()
        if command == "q":
            return True
        pending_tilt |= command == "t"
        wire_action = prepare_wire_action(
            action, raw_observation, held_grippers=commands.held_grippers, hold_right_arm=hold_right_arm,
        )
        # 服务端直接记录同一条消息中的 20D 指令，trace 保留覆盖前的 10D/20D 预测。
        bridge.send_action(wire_action, obs_seq, trace=trace)
        completed += 1
        submit_observation(saver, completed, obs_seq, raw_observation, logger=LOGGER)
    return False


def run_config(
    config: Mapping[str, Any],
    config_path: Path,
    max_iterations_override: int | None = None,
    *,
    manual_tilt_only: bool = False,
) -> None:
    """使用已校验的纯视觉配置运行，资产路径相对于原始配置文件。"""
    from .manual_tilt import ManualTilt, parse_manual_tilt_config

    if manual_tilt_only and not config.get("manual_tilt", {}).get("enabled", False):
        raise ValueError("--manual-tilt-only requires manual_tilt.enabled: true")
    connection = section(config, "connection")
    observation_config = section(config, "observation")
    runtime = section(config, "runtime")
    seed = int(config.get("seed", 0))
    sample_steps = int(config.get("num_steps", 10))
    if sample_steps <= 0:
        raise ValueError("num_steps must be positive")
    max_iterations = (
        int(runtime.get("max_iterations", 0))
        if max_iterations_override is None
        else int(max_iterations_override)
    )
    if max_iterations < 0:
        raise ValueError("max_iterations must be non-negative")

    if manual_tilt_only:
        policy = None
        image_keys = tuple(section(config, "model")["camera_map"].values())
        print("[startup] MANUAL TILT TEST: no model or JAX initialization; hold until t + Enter")
    else:
        policy_config = make_policy_config(config, config_path, relative_to_config=True)
        backend, devices = _jax_runtime()
        print_startup_summary(config, policy_config, mode="pi05", backend=backend, devices=devices)
        print("[startup] Loading pi0.5 model...")
        load_started = time.perf_counter()
        policy = _make_policy(policy_config)
        print(f"[startup] pi0.5 model loaded in {time.perf_counter() - load_started:.1f}s")
        image_keys = tuple(policy.robot_image_keys)
    bridge: RobotBridgeClient | None = None
    saver: ObservationSaver | None = None
    try:
        bridge = RobotBridgeClient(
            address=str(connection["address"]),
            port=int(connection["port"]),
            token=resolve_token(connection),
            add_port=optional_bool(connection.get("add_port"), "connection.add_port"),
            retry_interval_s=float(connection.get("retry_interval_s", 1.0)),
            ping_interval_s=float(connection.get("ping_interval_s", 20.0)),
            ping_timeout_s=float(connection.get("ping_timeout_s", 20.0)),
        )
        bridge.send_config(make_server_config(config, mode="pi05"))
        saver = start_observation_saver(
            config.get("logging", {}) or {},
            image_keys,
            saver_factory=ObservationSaver,
            logger=LOGGER,
        )
        timeout = float(connection.get("observation_timeout_s", 30.0))
        task = str(observation_config["language_prompt"])
        warmup_runs = int(runtime.get("warmup_runs", 1))

        print("[client] Waiting for robot warmup observation")
        obs_seq, raw_observation = bridge.receive_observation(timeout=timeout)
        tilt_config = parse_manual_tilt_config(config, warmup=raw_observation)
        if manual_tilt_only:
            from .manual_tilt import hold_action_chunk

            hold_action_chunk(raw_observation, tilt_config.action_horizon)
        else:
            warmup_observation = _prepare_policy_observation(raw_observation, policy, image_keys)
            for _ in range(warmup_runs):
                predict_robot_action_chunk(
                    policy, warmup_observation, task, seed=seed, num_steps=sample_steps
                )
        print(f"[client] Warmup observation sequence: {obs_seq}")
        if manual_tilt_only or runtime.get("auto_start", False) is False:
            input("[client] Ready. Press Enter to send START to the robot server... ")
        bridge.send_state("start")
        tilt = None
        if tilt_config is not None:
            tilt = ManualTilt(tilt_config)
            print(f"[manual-tilt] {tilt_config}")
            print("[manual-tilt] t + Enter to confirm tilt at the next chunk boundary; q + Enter to stop")
            print("[manual-tilt] The wrist will NOT return upright or resume pi0.5 afterward")
        commands = OperatorCommands(
            keep_gripper_open=section(config, "control").get("keep_gripper_open", False),
            single_right_arm=observation_config["single_arm_mode"],
            manual_tilt=tilt is not None,
        )
        with commands.listen():
            stopped = run_vision_loop(
                bridge,
                policy,
                task=task,
                image_keys=image_keys,
                observation_timeout_s=timeout,
                seed=seed,
                sample_steps=sample_steps,
                max_iterations=max_iterations,
                saver=saver,
                manual_tilt=tilt,
                commands=commands,
                manual_tilt_only=manual_tilt_only,
            )
        if max_iterations > 0 and not stopped:
            # Keep the DECO wire protocol: consume the observation produced after
            # the final action chunk before cleanup sends STOP.
            bridge.receive_observation(timeout=timeout)
    except KeyboardInterrupt:
        print("[client] Interrupted")
    finally:
        cleanup_deployment_resources(bridge, saver, logger=LOGGER)
        print("[client] Stopped")
