"""Observation-based left wrist tilt with optional straight translation; never resumes model control."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.spatial.transform import Rotation


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"manual_tilt {name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class ManualTiltConfig:
    axis_in_tool: tuple[float, float, float]
    angle_deg: float
    duration_s: float
    hold_s: float
    max_angular_speed_deg_s: float
    settle_timeout_s: float
    control_frequency: float
    steps_per_inference: int
    action_horizon: int
    quest_to_ee_matrix: tuple
    max_position_error_m: float
    max_position_speed_m_s: float
    translation_in_tool_m: tuple
    translation_in_base_m: tuple

    @classmethod
    def from_mapping(cls, mapping, *, control_frequency, steps_per_inference, action_horizon):
        if mapping is None:
            return None
        if not isinstance(mapping, Mapping):
            raise ValueError("manual_tilt must be a mapping")
        enabled = mapping.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError("manual_tilt enabled must be a boolean")
        if not enabled:
            return None
        frequency = _finite(control_frequency, "control_frequency")
        if frequency <= 0:
            raise ValueError("manual_tilt control_frequency must be positive")
        for name, value in (("steps_per_inference", steps_per_inference), ("action_horizon", action_horizon)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"manual_tilt {name} must be a positive integer")
        if steps_per_inference > action_horizon:
            raise ValueError("manual_tilt steps_per_inference must be <= action_horizon")
        try:
            axis = np.asarray(mapping.get("axis_in_tool", [0, 1, 0]), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("manual_tilt axis_in_tool must be a finite nonzero 3-vector") from exc
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.max(np.abs(axis)) == 0:
            raise ValueError("manual_tilt axis_in_tool must be a finite nonzero 3-vector")
        # Scale first so even large finite axis values can be normalized safely.
        axis = axis / np.max(np.abs(axis))
        axis = axis / np.linalg.norm(axis)
        angle = _finite(mapping.get("angle_deg", 15), "angle_deg")
        duration = _finite(mapping.get("duration_s", 3), "duration_s")
        hold = _finite(mapping.get("hold_s", 2), "hold_s")
        speed = _finite(mapping.get("max_angular_speed_deg_s", 30), "max_angular_speed_deg_s")
        timeout = _finite(mapping.get("settle_timeout_s", 10), "settle_timeout_s")
        if abs(angle) > 180:
            raise ValueError("manual_tilt abs(angle_deg) must be <= 180")
        if duration <= 0 or hold < 0 or speed <= 0 or timeout <= 0:
            raise ValueError("manual_tilt duration_s, speed and settle_timeout_s must be positive; hold_s must be nonnegative")
        if abs(angle) / duration > speed:
            raise ValueError("manual_tilt nominal angular speed exceeds max_angular_speed_deg_s")
        calibration = np.asarray(mapping.get("quest_to_ee_matrix"), dtype=float)
        if (calibration.shape != (4, 4) or not np.isfinite(calibration).all()
                or not np.allclose(calibration[3], [0, 0, 0, 1], atol=1e-7)
                or not np.allclose(calibration[:3, :3].T @ calibration[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(calibration[:3, :3]), 1, atol=1e-6)):
            raise ValueError("manual_tilt quest_to_ee_matrix must be the server's rigid 4x4 calibration (T_quest = T_ee @ C)")
        position_error = _finite(mapping.get("max_position_error_m", .02), "max_position_error_m")
        position_speed = _finite(mapping.get("max_position_speed_m_s", .01), "max_position_speed_m_s")
        if position_error <= 0 or position_speed <= 0:
            raise ValueError("manual_tilt position limits must be positive")
        translations = []
        for key in ("translation_in_tool_m", "translation_in_base_m"):
            vector = np.asarray(mapping.get(key, [0, 0, 0]), dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"manual_tilt {key} translation must be a finite 3-vector")
            if np.linalg.norm(vector) / duration > position_speed + 1e-12:
                raise ValueError("manual_tilt translation nominal speed exceeds position speed limit")
            translations.append(tuple(vector))
        if np.any(translations[0]) and np.any(translations[1]):
            raise ValueError("manual_tilt use only one translation frame")
        return cls(tuple(axis), angle, duration, hold, speed, timeout, frequency,
                   int(steps_per_inference), int(action_horizon),
                   tuple(map(tuple, calibration)), position_error, position_speed, *translations)


def parse_manual_tilt_config(root: Mapping, *, warmup: Mapping) -> ManualTiltConfig | None:
    raw = root.get("manual_tilt")
    if raw and raw.get("enabled", False):
        if warmup.get("gripper_hysteresis_enabled") is not False:
            raise ValueError("manual_tilt requires --no-gripper-hysteresis on the server")
        raw = {**raw, "quest_to_ee_matrix": warmup.get("calibration.quest_2_ee_left")}
    control = root.get("control", {})
    config = ManualTiltConfig.from_mapping(
        raw,
        control_frequency=control.get("control_frequency"),
        steps_per_inference=control.get("steps_per_inference"),
        action_horizon=control.get("action_horizon"),
    )
    if config is None:
        return None
    if root.get("task", 0) != 0:
        raise ValueError("manual_tilt requires task 0")
    if root.get("observation", {}).get("single_arm_mode", False):
        raise ValueError("manual_tilt requires dual-arm mode")
    if root.get("observation", {}).get("data_type", "vision") != "vision":
        raise ValueError("manual_tilt requires vision observations")
    if root.get("model", {}).get("state_action_profile", "dual-arm-20x20") != "dual-arm-20x20":
        raise ValueError("manual_tilt requires dual-arm-20x20 state_action_profile")
    if root.get("observation", {}).get("no_state_obs_mode", False):
        raise ValueError("manual_tilt requires measured pose state")
    return config


def _state(observation):
    state = np.asarray(observation.get("observation.state"), dtype=float)
    if state.shape != (20,) or not np.isfinite(state).all():
        raise ValueError("manual_tilt observation.state must be finite with shape (20,)")
    return state


def hold_action_chunk(observation, action_horizon: int) -> np.ndarray:
    """Zero Cartesian deltas with the observed gripper widths on the wire."""
    state = _state(observation)
    chunk = np.zeros((action_horizon, 20), dtype=np.float32)
    chunk[:, [3, 7, 13, 17]] = 1
    chunk[:, 9], chunk[:, 19] = state[6], state[13]
    return chunk


class ManualTilt:
    """Generate Quest body deltas for a physical EE rotation and straight path.

    Each call describes one executed prefix. The next call confirms that prefix
    has elapsed; horizon padding is identity and never advances the phase clock.
    The caller must send/execute exactly steps_per_inference rows per call.
    """

    def __init__(self, config: ManualTiltConfig):
        self.config = config
        self.active = False
        self.done = False
        self._elapsed = 0.0
        self._pending_duration = 0.0
        self._dwell_started = None
        self._calibration = np.asarray(config.quest_to_ee_matrix)
        self._inverse_calibration = np.linalg.inv(self._calibration)

    def _physical_pose(self, state):
        # State is T_episodeQuestStart^-1 @ T_currentQuest. The unknown
        # left world transform cancels; C remains a right-side transform.
        quest = np.eye(4)
        quest[:3, :3] = Rotation.from_rotvec(state[3:6]).as_matrix()
        quest[:3, 3] = state[:3]
        return quest @ self._inverse_calibration

    def start(self, observation) -> None:
        if self.active:
            raise RuntimeError("manual_tilt is already active; model control cannot resume")
        physical = self._physical_pose(_state(observation))
        self._anchor = physical[:3, 3].copy()
        self._start = Rotation.from_matrix(physical[:3, :3])
        self._translation = self._start.apply(self.config.translation_in_tool_m)
        if np.any(self.config.translation_in_base_m):
            episode_pose = np.asarray(observation.get("observation.left_episode_start_pose"), dtype=float)
            if episode_pose.shape != (6,) or not np.isfinite(episode_pose).all():
                raise ValueError("manual_tilt base translation requires observation.left_episode_start_pose; update/restart the robot server")
            self._translation = Rotation.from_rotvec(episode_pose[3:6]).inv().apply(
                self.config.translation_in_base_m)
        self._tilt_vector = np.asarray(self.config.axis_in_tool) * np.deg2rad(self.config.angle_deg)
        self._goal = self._start * Rotation.from_rotvec(self._tilt_vector)
        self.active = True

    def next_chunk(self, observation) -> np.ndarray:
        if not self.active:
            raise RuntimeError("manual_tilt must be started before generating actions")
        state = _state(observation)
        cfg = self.config
        chunk = hold_action_chunk(observation, cfg.action_horizon)
        physical = self._physical_pose(state)
        self._elapsed += self._pending_duration
        planned_position = self._anchor + self._translation * min(self._elapsed / cfg.duration_s, 1)
        position_error = np.linalg.norm(physical[:3, 3] - planned_position)
        if position_error > cfg.max_position_error_m:
            raise RuntimeError(
                f"manual_tilt position error {position_error:.4f} m exceeds "
                f"{cfg.max_position_error_m:.4f} m; stopping tilt")
        current = Rotation.from_matrix(physical[:3, :3])
        reached = ((current.inv() * self._goal).magnitude() <= np.deg2rad(1)
                   and np.linalg.norm(physical[:3, 3] - (self._anchor + self._translation)) <= .001)
        if self._elapsed + 1e-9 >= cfg.duration_s and reached:
            if self._dwell_started is None:
                self._dwell_started = self._elapsed
            if self._elapsed - self._dwell_started + 1e-9 >= cfg.hold_s:
                self.done = True
        else:
            self._dwell_started = None
        # Allow the full dwell after settling, but never chase indefinitely.
        deadline = cfg.duration_s + cfg.settle_timeout_s
        if self._dwell_started is not None:
            deadline += cfg.hold_s
        if not self.done and self._elapsed + 1e-9 >= deadline:
            raise TimeoutError("manual_tilt failed to settle at the target orientation")
        dt = 1 / cfg.control_frequency
        max_step = np.deg2rad(cfg.max_angular_speed_deg_s) * dt
        for index in range(cfg.steps_per_inference):
            progress = min((self._elapsed + (index + 1) * dt) / cfg.duration_s, 1)
            target = self._start * Rotation.from_rotvec(self._tilt_vector * progress)
            delta_vector = (current.inv() * target).as_rotvec()
            angle = np.linalg.norm(delta_vector)
            if angle > max_step:
                delta_vector *= max_step / angle
            next_rotation = current * Rotation.from_rotvec(delta_vector)
            target_position = self._anchor + self._translation * progress
            correction = target_position - physical[:3, 3]
            distance = np.linalg.norm(correction)
            max_translation = cfg.max_position_speed_m_s * dt
            if distance > max_translation:
                correction *= max_translation / distance
            target_physical = np.eye(4)
            target_physical[:3, :3] = next_rotation.as_matrix()
            target_physical[:3, 3] = physical[:3, 3] + correction
            # The server integrates Quest body deltas, then transforms back to EE.
            # Include pivot compensation; zero Quest translation is NOT zero EE translation.
            quest_now = physical @ self._calibration
            quest_next = target_physical @ self._calibration
            wire_delta = np.linalg.inv(quest_now) @ quest_next
            chunk[index, :3] = wire_delta[:3, 3]
            chunk[index, 3:9] = wire_delta[:3, :2].T.reshape(6)
            physical = target_physical
            current = next_rotation
        self._pending_duration = cfg.steps_per_inference * dt
        return chunk
