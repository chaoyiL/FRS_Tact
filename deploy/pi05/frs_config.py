"""Dependency-light validation for the FRS deployment configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral
from numbers import Real
from typing import Any


@dataclass(frozen=True)
class GripperHysteresisConfig:
    left_close_threshold: float
    left_reopen_threshold: float
    right_close_threshold: float
    right_reopen_threshold: float


@dataclass(frozen=True)
class Task1MotionGainConfig:
    approach_translation_gain: float
    right_approach_translation_gain: float
    translation_gain: float
    rotation_gain: float


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _boolean(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def parse_cache_reverse_steps(raw: Mapping[str, Any]) -> int | None:
    """显式指定要核对的训练缓存反演步数，省略时与部署步数一致。"""
    if "cache_reverse_steps" not in raw:
        return None
    steps = _integer(raw["cache_reverse_steps"], "frs.cache_reverse_steps")
    if steps <= 0:
        raise ValueError("frs.cache_reverse_steps must be positive")
    return steps


def parse_task_switch(config: Mapping[str, Any]) -> int:
    task = config.get("task", 0)
    if (
        isinstance(task, bool)
        or not isinstance(task, Integral)
        or int(task) not in (0, 1)
    ):
        raise ValueError("task must be 0 or 1")
    return int(task)


def parse_task1_motion_gain_config(
    config: Mapping[str, Any],
) -> Task1MotionGainConfig:
    if parse_task_switch(config) != 1:
        return Task1MotionGainConfig(
            approach_translation_gain=1.0,
            right_approach_translation_gain=1.0,
            translation_gain=1.0,
            rotation_gain=1.0,
        )
    raw = _mapping(config.get("task1"), "task1")
    return Task1MotionGainConfig(
        approach_translation_gain=_bounded_float(
            raw.get("approach_translation_gain"),
            "task1.approach_translation_gain",
            minimum=0.1,
            maximum=3.0,
        ),
        right_approach_translation_gain=_bounded_float(
            raw.get("right_approach_translation_gain"),
            "task1.right_approach_translation_gain",
            minimum=0.1,
            maximum=3.0,
        ),
        translation_gain=_bounded_float(
            raw.get("translation_gain"),
            "task1.translation_gain",
            minimum=0.1,
            maximum=3.0,
        ),
        rotation_gain=_bounded_float(
            raw.get("rotation_gain"),
            "task1.rotation_gain",
            minimum=0.1,
            maximum=2.0,
        ),
    )


def _bounded_float(value: Any, name: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    parsed = float(value)
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return parsed


def parse_gripper_hysteresis_config(
    config: Mapping[str, Any],
) -> GripperHysteresisConfig | None:
    """Thresholds for task 1 VLA translation selection, independent of hardware."""
    if parse_task_switch(config) != 1:
        return None
    raw = _mapping(config.get("task1"), "task1")
    values: dict[str, float] = {}
    for side in ("left", "right"):
        close_name = f"{side}_close_threshold"
        reopen_name = f"{side}_reopen_threshold"
        close = _bounded_float(
            raw.get(close_name),
            f"task1.{close_name}",
            minimum=0.0,
            maximum=1.05,
        )
        reopen = _bounded_float(
            raw.get(reopen_name),
            f"task1.{reopen_name}",
            minimum=0.0,
            maximum=1.05,
        )
        if close >= reopen:
            raise ValueError(
                f"task1.{close_name} must be less than task1.{reopen_name}"
            )
        values[close_name] = close
        values[reopen_name] = reopen
    return GripperHysteresisConfig(**values)


def validate_frs_config_section(config: Mapping[str, Any]) -> None:
    """Validate the FRS profile without importing JAX or training modules."""
    from .frs_spec import SharedFRSSpec, deployment_spec

    raw = _mapping(config.get("frs"), "frs")
    spec = deployment_spec(config)
    task = parse_task_switch(config)
    refresh = raw.get("tactile_refresh", "live")
    if refresh not in ("live", "frozen", "every_6"):
        raise ValueError("frs.tactile_refresh must be live, frozen, or every_6")
    if refresh != "live" and (not spec.aligned or spec.tr_variant != "full"):
        raise ValueError("non-live tactile refresh requires TR-07 full")
    noise_seed = raw.get("noise_seed", 0)
    if isinstance(noise_seed, bool) or not isinstance(noise_seed, Integral) or noise_seed < 0:
        raise ValueError("frs.noise_seed must be a non-negative integer")
    if not isinstance(raw.get("noise_trial_id", "default"), str) or not raw.get("noise_trial_id", "default"):
        raise ValueError("frs.noise_trial_id must be a non-empty string")
    model = _mapping(config.get("model"), "model")
    if model.get("state_action_profile") != spec.profile:
        raise ValueError(f"num_arms={spec.num_arms} requires model.state_action_profile={spec.profile!r}")
    if _integer(model.get("state_dim"), "model.state_dim") != spec.state_dim:
        raise ValueError(f"model.state_dim must be {spec.state_dim} for num_arms={spec.num_arms}")
    if _integer(model.get("robot_action_dim"), "model.robot_action_dim") != 10 * spec.num_arms:
        raise ValueError("model.robot_action_dim must be 10 times num_arms")
    valid_action_dims = (10,) if spec.num_arms == 1 else (20, 32)
    if _integer(model.get("action_dim"), "model.action_dim") not in valid_action_dims:
        raise ValueError(f"model.action_dim must be one of {valid_action_dims} for num_arms={spec.num_arms}")
    bypass = _boolean(raw.get("hard_low_gate_bypass", False), "frs.hard_low_gate_bypass")
    if bypass and not spec.supports_low_gate_bypass:
        raise ValueError("frs.hard_low_gate_bypass requires single-arm TR-04 or tactile-conditioned TR-07")
    if model.get("state_action_profile", "dual-arm-20x20") == "single-right-arm-7x10" and task != 0:
        raise ValueError("single-right-arm FRS deployment requires task=0")
    parse_task1_motion_gain_config(config)
    if not _boolean(raw.get("enabled", True), "frs.enabled"):
        raise ValueError("deploy.pi05 requires frs.enabled=true")
    parse_gripper_hysteresis_config(config)
    _boolean(
        raw.get("verify_source_checkpoint_fingerprint", False),
        "frs.verify_source_checkpoint_fingerprint",
    )
    if isinstance(spec, SharedFRSSpec) and raw.get("verify_source_checkpoint_fingerprint"):
        raise ValueError("shared-v1 has no source checkpoint fingerprint")
    if parse_cache_reverse_steps(raw) is not None and isinstance(spec, SharedFRSSpec):
        raise ValueError("shared-v1 does not support frs.cache_reverse_steps")
    required = (
        "checkpoint",
        "tactile_encoder_checkpoint",
        "tactile_keys",
        "tactile_window_divisor",
        "reverse_steps",
        "reverse_solver",
        "decode_steps",
        "decode_solver",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"missing FRS config values: {missing}")
    tactile_keys = raw["tactile_keys"]
    if not isinstance(tactile_keys, (list, tuple)):
        raise ValueError("frs.tactile_keys must be a list")
    if tuple(tactile_keys) != spec.tactile_keys:
        raise ValueError(f"frs.tactile_keys must be {spec.tactile_keys!r} in this order")
    observation = _mapping(config.get("observation"), "observation")
    if observation.get("data_type") != "vitac":
        raise ValueError("FRS deployment requires observation.data_type='vitac'")
    control = _mapping(config.get("control"), "control")
    if task == 1:
        control_frequency = _bounded_float(
            control.get("control_frequency"),
            "control.control_frequency",
            minimum=0.1,
            maximum=1000.0,
        )
        if control_frequency != 10.0:
            raise ValueError("Task 1 control.control_frequency must be 10.0")
    steps = _integer(control.get("steps_per_inference"), "control.steps_per_inference")
    horizon = _integer(control.get("action_horizon"), "control.action_horizon")
    if steps != horizon:
        raise ValueError("FRS deployment requires steps_per_inference == action_horizon")
    divisor = _integer(raw["tactile_window_divisor"], "frs.tactile_window_divisor")
    if horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {horizon}.")
    if divisor <= 0:
        raise ValueError(f"window_divisor must be positive, got {divisor}.")
    if horizon % divisor:
        raise ValueError(
            f"action_horizon ({horizon}) must be divisible by window_divisor ({divisor})."
        )
