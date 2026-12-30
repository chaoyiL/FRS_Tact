"""用 π0.5 双腕与状态特征控制部署中的夹爪常开。"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np

from deploy.pi05.deployment import DUAL_ARM_PROFILE, prepare_observation
from deploy.pi05.frs_protocol import FRSChunkStart, FRSSteerRequest

from . import CAMERA_KEYS
from .capture import LeftCapture
from .model import FEATURE_DIM

LOGGER = logging.getLogger(__name__)
_SIDES = ("left", "right")


class ReadinessGate:
    """对每个受控夹爪独立累计连续正例，一旦就绪便永久交还策略控制。"""

    def __init__(
        self,
        *,
        sides: tuple[str, ...],
        score: Callable[[str, np.ndarray], float],
        threshold: float,
        consecutive: int,
    ) -> None:
        if not isinstance(sides, tuple) or not sides or len(set(sides)) != len(sides):
            raise ValueError("sides must be a nonempty tuple without duplicates")
        if any(side not in _SIDES for side in sides):
            raise ValueError("sides must contain only left and right")
        if not callable(score):
            raise ValueError("score must be callable")
        if isinstance(threshold, bool) or not isinstance(threshold, Real):
            raise ValueError("threshold must be a finite probability in (0, 1)")
        if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be a finite probability in (0, 1)")
        if isinstance(consecutive, bool) or not isinstance(consecutive, Integral) or consecutive <= 0:
            raise ValueError("consecutive must be a positive integer")
        self._sides = sides
        self._score = score
        self._threshold = float(threshold)
        self._consecutive = int(consecutive)
        self._held_grippers = frozenset(sides)
        self._streaks = dict.fromkeys(sides, 0)

    @property
    def held_grippers(self) -> frozenset[str]:
        """尚未交还策略控制、需要保持全开的受控夹爪。"""
        return self._held_grippers

    def _scores(self, features: np.ndarray) -> dict[str, float]:
        array = np.asarray(features)
        if array.dtype != np.float32 or array.shape != (2, FEATURE_DIM) or not np.isfinite(array).all():
            raise ValueError(f"readiness features must be finite float32 with shape (2, {FEATURE_DIM})")
        probabilities: dict[str, float] = {}
        for index, side in enumerate(_SIDES):
            if side not in self._held_grippers:
                continue
            value = self._score(side, array[index])
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError(f"{side} readiness score must be a finite probability in [0, 1]")
            probability = float(value)
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError(f"{side} readiness score must be a finite probability in [0, 1]")
            probabilities[side] = probability
        return probabilities

    def warmup(self, features: np.ndarray) -> None:
        """预热两侧分类头，不改变连续计数和夹爪状态。"""
        self._scores(features)

    def observe(self, features: np.ndarray) -> dict[str, float]:
        """用左、右顺序的 (2, 4116) 特征原子更新就绪状态。"""
        probabilities = self._scores(features)
        for side, probability in probabilities.items():
            streak = self._streaks[side] + 1 if probability >= self._threshold else 0
            self._streaks[side] = streak
            LOGGER.info(
                "grasp readiness side=%s probability=%.6f consecutive=%d/%d",
                side, probability, streak, self._consecutive,
            )
            if streak >= self._consecutive:
                self._held_grippers = self._held_grippers - {side}
                LOGGER.info("grasp readiness released side=%s", side)
        return probabilities


class _ReadinessPolicy:
    """复用生成动作的同一次 π0.5 前缀计算，不改变动作采样。"""

    def __init__(self, policy: Any, on_features: Callable[[np.ndarray], None]) -> None:
        self._policy = policy
        self._on_features = on_features

    def predict_action_chunk(self, observation: Mapping[str, Any], task: str, *, seed: int, num_steps: int) -> Any:
        actions, features = self._policy.predict_action_chunk_with_readiness(
            observation, task, seed=seed, num_steps=num_steps
        )
        self._on_features(features)
        return actions

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)


class _ReadinessBridge:
    """复用原循环的请求有效性、重试和命令轮询。"""

    hold_right_arm = False  # 自动判定只接管夹爪，不锁定腕部运动。

    def __init__(
        self, bridge: Any, policy: Any, gate: ReadinessGate, task: str,
        image_keys: Sequence[str], capture: LeftCapture | None,
    ) -> None:
        self._bridge = bridge
        self._policy = policy
        self._gate = gate
        self._task = task
        self._image_keys = image_keys
        self._capture = capture
        self._last_capture_seq = -1
        self._seen_requests: set[int] = set()
        self._last_scored_seq = -1
        self._vision_seq: int | None = None
        self._frs_observation: Mapping[str, Any] | None = None

    @property
    def held_grippers(self) -> frozenset[str]:
        return self._gate.held_grippers

    def receive_observation(self, timeout: float | None = None) -> tuple[int, Mapping[str, Any]]:
        obs_seq, observation = self._bridge.receive_observation(timeout=timeout)
        if self._capture is not None and obs_seq > self._last_capture_seq:
            self._last_capture_seq = obs_seq
            self._capture.update(observation, obs_seq=obs_seq)
        self._vision_seq = obs_seq if self.held_grippers and obs_seq > self._last_scored_seq else None
        return obs_seq, observation

    def observe_vision(self, features: np.ndarray) -> None:
        """只累计动作推理所用的新观测，重复或乱序序号不计数。"""
        if self._vision_seq is not None:
            self._gate.observe(features)
            self._last_scored_seq = self._vision_seq
            self._vision_seq = None

    def receive_frs_message(self, timeout: float | None = None) -> Any:
        message = self._bridge.receive_frs_message(timeout)
        if self._capture is not None:
            if isinstance(message, FRSChunkStart):
                self._seen_requests.clear()
                self._capture.update(message.observation, chunk_id=message.chunk_id, obs_seq=message.obs_seq)
            elif isinstance(message, FRSSteerRequest) and message.request_id not in self._seen_requests:
                self._seen_requests.add(message.request_id)
                self._capture.update(message.observation, chunk_id=message.chunk_id,
                                     request_id=message.request_id, action_index=message.action_index)
        self._frs_observation = (
            message.observation if self.held_grippers and isinstance(message, FRSSteerRequest) else None
        )
        return message

    def poll(self) -> None:
        # FRS 只在通过协议检查且首次处理该 request_id 时调用 poll。
        if self._frs_observation is not None:
            observation = prepare_observation(
                self._frs_observation, state_dim=self._policy.config.state_dim, image_keys=self._image_keys
            )
            self._frs_observation = None
            features = self._policy.extract_readiness_features(observation, self._task)
            self._gate.observe(features)
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._bridge, name)


def run_rollout(
    bridge: Any,
    policy: Any,
    *,
    frs: Any | None,
    gate: ReadinessGate,
    task: str,
    image_keys: Sequence[str],
    observation_timeout_s: float,
    action_ack_timeout_s: float,
    seed: int,
    sample_steps: int,
    max_iterations: int,
    saver: Any | None,
    capture: LeftCapture | None = None,
) -> None:
    """在原有视觉或 FRS 循环中，用就绪判定替代人工夹爪命令。

    视觉模式按新的 obs_seq 计数；FRS 模式按每个 chunk 内的新请求计数。
    模型预热、启动和结束后的协议收尾由调用方负责。
    """
    if policy.config.state_action_profile != DUAL_ARM_PROFILE or policy.config.state_dim != 20:
        raise ValueError("grasp readiness requires the dual-arm 20D T1 policy")
    readiness_bridge = _ReadinessBridge(bridge, policy, gate, task, image_keys, capture)
    common = dict(
        task=task,
        image_keys=image_keys,
        observation_timeout_s=observation_timeout_s,
        seed=seed,
        sample_steps=sample_steps,
        saver=saver,
        commands=readiness_bridge,
    )
    if frs is None:
        from deploy.pi05.pi05_client import run_vision_loop

        wrapped_policy = _ReadinessPolicy(policy, readiness_bridge.observe_vision)
        run_vision_loop(readiness_bridge, wrapped_policy, max_iterations=max_iterations, **common)
    else:
        from deploy.pi05.remote_client import run_frs_loop

        run_frs_loop(
            readiness_bridge,
            frs,
            action_ack_timeout_s=action_ack_timeout_s,
            max_chunks=max_iterations,
            **common,
        )
