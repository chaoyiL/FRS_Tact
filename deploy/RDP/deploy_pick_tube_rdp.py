#!/usr/bin/env python3
"""Run a pick-tube RDP checkpoint against the VB3 robot bridge."""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any

import cv2
import dill
import hydra
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from reactive_diffusion_policy.deploy.bridge_client import RobotBridgeClient
from reactive_diffusion_policy.deploy.tactile_encoder_torch import load_tactile_resnet18
from reactive_diffusion_policy.model.tactile_pca import BimanualTactilePCA
from reactive_diffusion_policy.common.artifact_manifest import (
    ArtifactManifest,
    sha256_file,
)
from reactive_diffusion_policy.common.pick_tube_action_contract import (
    DUAL_ARM_20X20,
    DUAL_ARM_PROFILE,
    SINGLE_RIGHT_ARM_7X10,
    StateActionProfile,
    resolve_state_action_profile,
)
from right_arm_adapter import expand_right_action, project_right_state


CAMERA_KEYS = ("observation.images.camera0", "observation.images.camera1")
TACTILE_KEYS = (
    "observation.images.tactile_left_0",
    "observation.images.tactile_right_0",
    "observation.images.tactile_left_1",
    "observation.images.tactile_right_1",
)
STATE_KEY = "observation.state"
IMAGE_SIZE = 224
STATE_DIM = 20
RDP_EXECUTION_PROTOCOL = "rdp_step_v3"


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    for section in ("model", "connection", "control", "runtime"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing config section: {section}")
    if "controller_frequency" in config["control"]:
        raise ValueError("control.controller_frequency is configured on the robot server")
    return config


def resolve_path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def prepare_inference_config(cfg: Any) -> None:
    transforms = cfg.policy.obs_encoder.get("random_transforms")
    if transforms and transforms[0].get("type") == "RandomCrop":
        cfg.policy.obs_encoder.random_transforms = [transforms[0]]


def _load_checkpoint_payload(path: Path, role: str) -> Any:
    try:
        with path.open("rb") as file:
            return torch.load(
                file,
                pickle_module=dill,
                weights_only=False,
                map_location="cpu",
            )
    except Exception as exc:
        raise RuntimeError(f"Failed to inspect {role} checkpoint {path}: {exc}") from exc


def _checkpoint_cfg(payload: Any, role: str, checkpoint: Path) -> Any:
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"{role} checkpoint {checkpoint} payload must be a mapping containing cfg"
        )
    if "cfg" not in payload:
        raise ValueError(f"{role} checkpoint {checkpoint} is missing cfg")
    cfg = payload["cfg"]
    if cfg is None:
        raise ValueError(f"{role} checkpoint {checkpoint} has cfg=None")
    if OmegaConf.is_dict(cfg):
        return cfg
    if isinstance(cfg, Mapping) and not OmegaConf.is_config(cfg):
        try:
            return OmegaConf.create(cfg)
        except Exception as exc:
            raise ValueError(
                f"{role} checkpoint {checkpoint} cfg could not be normalized "
                f"as mapping metadata: {exc}"
            ) from exc
    raise ValueError(
        f"{role} checkpoint {checkpoint} cfg must be mapping metadata, "
        f"got {type(cfg).__name__}"
    )


def _tactile_dim(
    cfg: Any,
    role: str,
    field: str,
    checkpoint: Path | None = None,
) -> int:
    key = f"shape_meta.{field}.tactile_embedding.shape"
    checkpoint_label = f" checkpoint {checkpoint}" if checkpoint is not None else " checkpoint"
    try:
        shape = OmegaConf.select(cfg, key)
    except Exception as exc:
        raise ValueError(
            f"{role}{checkpoint_label} could not resolve {key}: {exc}"
        ) from exc
    if (
        not isinstance(shape, Sequence)
        or isinstance(shape, (str, bytes))
        or len(shape) != 1
    ):
        raise ValueError(f"{role}{checkpoint_label} is missing a valid {key}")
    try:
        dimension = shape[0]
    except Exception as exc:
        raise ValueError(
            f"{role}{checkpoint_label} could not resolve {key}: {exc}"
        ) from exc
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        try:
            invalid_shape = list(shape)
        except Exception as exc:
            raise ValueError(
                f"{role}{checkpoint_label} could not resolve {key}: {exc}"
            ) from exc
        raise ValueError(
            f"{role}{checkpoint_label} has invalid {key}: {invalid_shape}"
        )
    return dimension


def validate_tactile_dimensions(
    pca_dim: int,
    ldp_cfg: Any,
    at_cfg: Any,
    ldp_checkpoint: Path,
    at_checkpoint: Path,
) -> None:
    dimensions = {
        "PCA output": pca_dim,
        f"LDP obs ({ldp_checkpoint})": _tactile_dim(
            ldp_cfg, "LDP", "obs", ldp_checkpoint
        ),
        f"LDP extended_obs ({ldp_checkpoint})": _tactile_dim(
            ldp_cfg, "LDP", "extended_obs", ldp_checkpoint
        ),
        f"AT obs ({at_checkpoint})": _tactile_dim(at_cfg, "AT", "obs", at_checkpoint),
        f"AT extended_obs ({at_checkpoint})": _tactile_dim(
            at_cfg, "AT", "extended_obs", at_checkpoint
        ),
    }
    if len(set(dimensions.values())) != 1:
        details = ", ".join(
            f"{source}={dimension}D" for source, dimension in dimensions.items()
        )
        raise ValueError(
            f"Tactile embedding dimension mismatch: {details}. "
            "Use matching PCA, AT, and LDP artifacts."
        )


def _state_action_dim(
    cfg: Any,
    role: str,
    field: str,
    checkpoint: Path,
) -> int:
    key = (
        "shape_meta.obs.observation_state.shape"
        if field == "state"
        else "shape_meta.action.shape"
    )
    try:
        shape = OmegaConf.select(cfg, key)
    except Exception as exc:
        raise ValueError(
            f"{role} {field} checkpoint {checkpoint} could not resolve {key}: {exc}"
        ) from exc
    if (
        not isinstance(shape, Sequence)
        or isinstance(shape, (str, bytes))
        or len(shape) != 1
    ):
        raise ValueError(
            f"{role} {field} checkpoint {checkpoint} is missing a valid {key}"
        )
    dimension = shape[0]
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError(
            f"{role} {field} checkpoint {checkpoint} has invalid {key}: {list(shape)}"
        )
    return dimension


def validate_state_action_dimensions(
    profile: StateActionProfile,
    ldp_cfg: Any,
    at_cfg: Any,
    ldp_checkpoint: Path,
    at_checkpoint: Path,
) -> None:
    expected = {"state": profile.state_dim, "action": profile.action_dim}
    for role, cfg, checkpoint in (
        ("LDP", ldp_cfg, ldp_checkpoint),
        ("AT", at_cfg, at_checkpoint),
    ):
        for field, expected_dim in expected.items():
            actual_dim = _state_action_dim(cfg, role, field, checkpoint)
            if actual_dim != expected_dim:
                raise ValueError(
                    f"{role} {field} dimension mismatch for profile {profile.name}: "
                    f"expected {expected_dim}D, got {actual_dim}D in {checkpoint}"
                )


def validate_artifact_pairing(
    ldp_cfg: Any,
    at_cfg: Any,
    at_checkpoint: Path,
    *,
    artifact_verification: str,
    tactile_pca_path: Path | None = None,
) -> None:
    """Reject identity-mismatched v2 bundles before policy construction."""
    if artifact_verification not in {"strict", "legacy-compatible"}:
        raise ValueError(
            "artifact_verification must be 'strict' or 'legacy-compatible'"
        )
    ldp_value = OmegaConf.select(ldp_cfg, "artifacts")
    at_value = OmegaConf.select(at_cfg, "artifacts")
    if (ldp_value is None) != (at_value is None):
        missing_role = "LDP" if ldp_value is None else "AT"
        raise ValueError(
            f"{missing_role} checkpoint is missing artifacts metadata; "
            "v1/v2 checkpoint mixing is not supported"
        )
    if ldp_value is None:
        if artifact_verification == "strict":
            raise ValueError("LDP checkpoint is missing artifacts metadata in strict mode")
        warnings.warn(
            "Loading legacy checkpoints without artifact identity verification",
            UserWarning,
            stacklevel=2,
        )
        return

    ldp_manifest = ArtifactManifest.from_dict(ldp_value, role="LDP")
    at_manifest = ArtifactManifest.from_dict(at_value, role="AT")
    shared_fields = (
        ("dataset_digest", "dataset"),
        ("split_digest", "dataset split"),
        ("action_representation_version", "action representation"),
        ("action_contract", "action contract"),
        ("normalizer_version", "normalizer version"),
        ("normalizer_sha256", "normalizer"),
        ("pca_sha256", "PCA"),
        ("tactile_cache_sha256", "tactile cache"),
    )
    for field, label in shared_fields:
        if getattr(ldp_manifest, field) != getattr(at_manifest, field):
            raise ValueError(f"LDP and AT {label} artifact identities do not match")

    actual_at_sha256 = sha256_file(Path(at_checkpoint))
    if ldp_manifest.at_sha256 != actual_at_sha256:
        raise ValueError("LDP expected a different AT checkpoint artifact")
    if not ldp_manifest.latent_target_mode.startswith("posterior_mode_"):
        raise ValueError("LDP latent target mode is not deterministic")
    if tactile_pca_path is not None:
        actual_pca_sha256 = sha256_file(Path(tactile_pca_path))
        if ldp_manifest.pca_sha256 != actual_pca_sha256:
            raise ValueError("Configured PCA artifact does not match checkpoint metadata")


def validate_release_qualification(
    ldp_cfg: Any,
    at_cfg: Any,
    *,
    slow_update_interval: int,
    ldp_checkpoint: Path,
    at_checkpoint: Path,
    allow_unqualified_checkpoint: bool = False,
) -> None:
    """Require release evidence compatible with the fixed robot slow16 schedule."""
    if (
        isinstance(slow_update_interval, bool)
        or not isinstance(slow_update_interval, int)
        or slow_update_interval != 16
    ):
        raise ValueError(
            "Deployment control.slow_update_interval must be exactly 16, "
            f"got {slow_update_interval!r}"
        )

    if allow_unqualified_checkpoint:
        warnings.warn(
            "UNQUALIFIED CHECKPOINT override enabled: release qualification "
            f"checks are disabled for LDP {ldp_checkpoint} and AT {at_checkpoint}.",
            UserWarning,
            stacklevel=2,
        )
        return

    for role, cfg, checkpoint in (
        ("LDP", ldp_cfg, ldp_checkpoint),
        ("AT", at_cfg, at_checkpoint),
    ):
        evidence = OmegaConf.select(cfg, "release_validation")
        if not OmegaConf.is_dict(evidence):
            raise ValueError(
                f"{role} checkpoint {checkpoint} is missing release_validation evidence"
            )

        n_obs_steps = OmegaConf.select(cfg, "n_obs_steps")
        ratio = OmegaConf.select(cfg, "dataset_obs_temporal_downsample_ratio")
        for field, value in (
            ("n_obs_steps", n_obs_steps),
            ("dataset_obs_temporal_downsample_ratio", ratio),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"{role} checkpoint {checkpoint} {field} must be a non-boolean integer"
                )
        phase_start = n_obs_steps * ratio - 1
        if phase_start != 3:
            raise ValueError(
                f"{role} checkpoint {checkpoint} derived phase_start must be exactly 3"
            )

        score = OmegaConf.select(evidence, "score")
        if (
            isinstance(score, bool)
            or not isinstance(score, Real)
            or not math.isfinite(float(score))
        ):
            raise ValueError(
                f"{role} checkpoint {checkpoint} release_validation.score "
                "must be finite"
            )

        evidence_phase_start = OmegaConf.select(evidence, "phase_start")
        if (
            isinstance(evidence_phase_start, bool)
            or not isinstance(evidence_phase_start, int)
            or evidence_phase_start != 3
        ):
            raise ValueError(
                f"{role} checkpoint {checkpoint} release_validation phase_start "
                "must be exactly 3"
            )

        release_interval = OmegaConf.select(
            evidence, "deployment_slow_update_interval"
        )
        if (
            isinstance(release_interval, bool)
            or not isinstance(release_interval, int)
            or release_interval != 16
        ):
            raise ValueError(
                f"{role} checkpoint {checkpoint} release_validation "
                "deployment_slow_update_interval must be exactly 16"
            )

        passed = OmegaConf.select(evidence, "passed")
        if passed is not True:
            raise ValueError(
                f"{role} checkpoint {checkpoint} release_validation.passed "
                "must be exactly True"
            )

        if checkpoint.name != "deployable.ckpt":
            raise ValueError(
                f"{role} checkpoint {checkpoint} must be named deployable.ckpt; "
                "latest.ckpt is recovery-only"
            )


def load_policy(
    ldp_checkpoint: Path,
    at_checkpoint: Path,
    device: torch.device,
    num_inference_steps: int,
    tactile_embedding_dim: int,
    slow_update_interval: int,
    profile: StateActionProfile = DUAL_ARM_20X20,
    artifact_verification: str = "strict",
    tactile_pca_path: Path | None = None,
    allow_unqualified_checkpoint: bool = False,
):
    payload = _load_checkpoint_payload(ldp_checkpoint, "LDP")
    at_payload = _load_checkpoint_payload(at_checkpoint, "AT")
    cfg = copy.deepcopy(_checkpoint_cfg(payload, "LDP", ldp_checkpoint))
    at_cfg = _checkpoint_cfg(at_payload, "AT", at_checkpoint)
    OmegaConf.set_struct(cfg, False)
    from baseline_loading import is_baseline_config, load_baseline_policy
    if is_baseline_config(cfg):
        return load_baseline_policy(
            payload, at_payload, cfg, at_cfg, device=device,
            num_inference_steps=num_inference_steps,
            pca_output_dim=tactile_embedding_dim, profile=profile,
            slow_update_interval=slow_update_interval,
        )
    validate_tactile_dimensions(
        tactile_embedding_dim,
        cfg,
        at_cfg,
        ldp_checkpoint,
        at_checkpoint,
    )
    validate_state_action_dimensions(
        profile, cfg, at_cfg, ldp_checkpoint, at_checkpoint
    )
    validate_artifact_pairing(
        cfg,
        at_cfg,
        at_checkpoint,
        artifact_verification=artifact_verification,
        tactile_pca_path=tactile_pca_path,
    )
    validate_release_qualification(
        cfg,
        at_cfg,
        slow_update_interval=slow_update_interval,
        ldp_checkpoint=ldp_checkpoint,
        at_checkpoint=at_checkpoint,
        allow_unqualified_checkpoint=allow_unqualified_checkpoint,
    )
    cfg.at_load_dir = str(at_checkpoint)
    cfg.policy.at.load_dir = str(at_checkpoint)
    cfg.policy.at.device = str(device)
    prepare_inference_config(cfg)

    workspace_class = hydra.utils.get_class(cfg._target_)
    workspace = workspace_class(cfg)
    workspace.load_payload(payload)
    policy = workspace.ema_model if bool(cfg.training.use_ema) else workspace.model
    policy.at.set_normalizer(policy.normalizer)
    policy.num_inference_steps = int(num_inference_steps)
    policy.eval().to(device)
    return policy, cfg


def _rgb_image(value: Any, key: str) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{key} must be HWC RGB, got {image.shape}")
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating) and float(image.max(initial=0.0)) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(image)


class PickTubeRDPRuntime:
    def __init__(
        self,
        policy,
        tactile_encoder,
        device: torch.device,
        tactile_pca,
        slow_update_interval: int,
        dataset_obs_temporal_downsample_ratio: int,
        n_obs_steps: int,
        profile: StateActionProfile = DUAL_ARM_20X20,
        control_frequency: float = 30.0,
    ) -> None:
        if slow_update_interval < 1:
            raise ValueError("slow_update_interval must be positive")
        if dataset_obs_temporal_downsample_ratio < 1 or n_obs_steps < 1:
            raise ValueError("Observation steps and temporal downsample ratio must be positive")
        self.policy = policy
        self.tactile_encoder = tactile_encoder
        self.device = device
        self.tactile_pca = tactile_pca
        self.slow_update_interval = slow_update_interval
        self.temporal_downsample_ratio = dataset_obs_temporal_downsample_ratio
        self.n_obs_steps = n_obs_steps
        self.profile = profile
        if not math.isfinite(control_frequency) or control_frequency <= 0:
            raise ValueError("control_frequency must be finite and positive")
        self.control_frequency = float(control_frequency)
        self.reset()

    def reset(self) -> None:
        self.step = 0
        self.latent_action: torch.Tensor | None = None
        self.tactile_history: list[torch.Tensor] = []
        self.observation_history: list[dict[str, torch.Tensor]] = []
        self.observation_timestamps: list[float] = []
        self.plan_timestamp: float | None = None
        self.last_decoder_tick = -1

    def _action_for_execution(self, action, observation):
        """Legacy policies already predict wire-relative per-step increments."""
        return action

    def _history_at_times(self, timestamps: np.ndarray) -> list[dict[str, torch.Tensor]]:
        """Nearest recorded frames on the training time grid; no synthetic images."""
        available = np.asarray(self.observation_timestamps, dtype=np.float64)
        indices = np.abs(available[:, None] - timestamps[None, :]).argmin(axis=0)
        return [self.observation_history[int(index)] for index in indices]

    def _prepare_observation(
        self, observation: dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        missing = [
            key for key in (*CAMERA_KEYS, *TACTILE_KEYS, STATE_KEY) if key not in observation
        ]
        if missing:
            raise ValueError(f"Robot observation is missing keys: {missing}")

        bridge_state = np.asarray(observation[STATE_KEY], dtype=np.float32)
        if bridge_state.shape != (STATE_DIM,) or not np.isfinite(bridge_state).all():
            raise ValueError(
                f"Expected finite {STATE_DIM}D state, got {bridge_state.shape}"
            )
        state = (
            project_right_state(observation)
            if self.profile == SINGLE_RIGHT_ARM_7X10
            else bridge_state
        )

        camera_images = [_rgb_image(observation[key], key) for key in CAMERA_KEYS]
        tactile_images = [_rgb_image(observation[key], key) for key in TACTILE_KEYS]
        camera_tensor = torch.from_numpy(np.stack(camera_images)).to(self.device)
        camera_tensor = camera_tensor.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        tactile_tensor = torch.from_numpy(np.stack(tactile_images)).to(self.device)
        tactile_tensor = tactile_tensor.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        raw_tactile_embedding = self.tactile_encoder(tactile_tensor)
        if raw_tactile_embedding.shape != (4, 512):
            raise RuntimeError(
                f"Expected four 512D tactile embeddings, got {raw_tactile_embedding.shape}"
            )
        tactile_embedding = self.tactile_pca(raw_tactile_embedding).reshape(1, 1, -1)
        if tactile_embedding.shape[-1] != self.tactile_pca.output_dim:
            raise RuntimeError(
                f"Expected {self.tactile_pca.output_dim}D tactile embedding, "
                f"got {tactile_embedding.shape}"
            )

        obs_dict = {
            "camera1": camera_tensor[0].reshape(1, 1, 3, IMAGE_SIZE, IMAGE_SIZE),
            "camera2": camera_tensor[1].reshape(1, 1, 3, IMAGE_SIZE, IMAGE_SIZE),
            "observation_state": torch.from_numpy(state).to(self.device).reshape(1, 1, -1),
            "tactile_embedding": tactile_embedding,
        }
        return obs_dict, tactile_embedding

    def _padded_observation_history(self) -> list[dict[str, torch.Tensor]]:
        raw_steps = self.n_obs_steps * self.temporal_downsample_ratio
        if self.observation_timestamps:
            times = self.observation_timestamps[-1] + np.arange(1 - raw_steps, 1) / self.control_frequency
            return self._history_at_times(times)
        history = self.observation_history[-raw_steps:]
        if not history:
            raise RuntimeError("Observation history is empty")

        if len(history) < raw_steps:
            history = [history[0]] * (raw_steps - len(history)) + history
        return history

    def _slow_policy_observation(self) -> dict[str, torch.Tensor]:
        """Build the same temporally-downsampled history used by the dataset."""
        history = self._padded_observation_history()

        # The dataset selects [1, 3] from a four-frame window when ratio=2.
        selected = history[self.temporal_downsample_ratio - 1::self.temporal_downsample_ratio]
        if len(selected) != self.n_obs_steps:
            raise RuntimeError(
                f"Expected {self.n_obs_steps} slow observations, got {len(selected)}"
            )
        return {
            key: torch.cat([frame[key] for frame in selected], dim=1)
            for key in selected[0]
        }

    @torch.inference_mode()
    def predict(self, observation: dict[str, Any]) -> tuple[np.ndarray, bool]:
        timestamp = observation.get("observation.timestamp")
        if timestamp is not None:
            if isinstance(timestamp, (bool, np.bool_)) or not isinstance(timestamp, Real) or not math.isfinite(timestamp):
                raise ValueError("observation.timestamp must be finite")
            timestamp = float(timestamp)
            if self.observation_timestamps:
                gap = timestamp - self.observation_timestamps[-1]
                if gap <= 0:
                    raise ValueError("observation.timestamp must strictly increase")
                if gap > self.slow_update_interval / self.control_frequency:
                    # A discontinuity invalidates the old plan and touch context.
                    self.reset()
        elif self.observation_timestamps:
            raise ValueError("observation.timestamp disappeared during a timed rollout")
        current_obs, tactile_embedding = self._prepare_observation(observation)
        self.observation_history.append(current_obs)
        raw_steps = self.n_obs_steps * self.temporal_downsample_ratio
        if timestamp is not None:
            self.observation_timestamps.append(timestamp)
            retained = raw_steps + self.slow_update_interval + 1
            self.observation_history = self.observation_history[-retained:]
            self.observation_timestamps = self.observation_timestamps[-retained:]
        elif len(self.observation_history) > raw_steps:
            self.observation_history = self.observation_history[-raw_steps:]

        tick = 0
        if timestamp is not None:
            if self.plan_timestamp is not None:
                tick = int(math.floor((timestamp - self.plan_timestamp) * self.control_frequency + 0.5))
            slow_update = (
                self.latent_action is None or tick >= self.slow_update_interval
                or tick <= self.last_decoder_tick
            )
        else:
            # Offline callers without capture metadata retain their sampled-frame API.
            slow_update = self.latent_action is None or self.step % self.slow_update_interval == 0
        if slow_update:
            obs_dict = self._slow_policy_observation()
            result = self.policy.predict_action(
                obs_dict,
                dataset_obs_temporal_downsample_ratio=self.temporal_downsample_ratio,
                return_latent_action=True,
            )
            self.latent_action = result["action"][:, 0].detach()
            if timestamp is not None:
                self.plan_timestamp = timestamp
                tick = 0
            # Match the official runner: start decoding with the complete raw
            # observation window, then extend it once per control step.
            self.tactile_history = [
                frame["tactile_embedding"]
                for frame in self._padded_observation_history()
            ]
        elif timestamp is None:
            self.tactile_history.append(tactile_embedding)

        if timestamp is not None:
            times = self.plan_timestamp + np.arange(1 - raw_steps, tick + 1) / self.control_frequency
            self.tactile_history = [frame["tactile_embedding"] for frame in self._history_at_times(times)]
            self.last_decoder_tick = tick

        extended_obs = {"tactile_embedding": torch.cat(self.tactile_history, dim=1)}
        result = self.policy.predict_from_latent_action(
            self.latent_action,
            extended_obs,
            extended_obs_last_step=len(self.tactile_history),
            dataset_obs_temporal_downsample_ratio=self.temporal_downsample_ratio,
        )
        action = result["action"][0, -1].detach().float().cpu().numpy()
        if action.shape != (self.profile.action_dim,) or not np.isfinite(action).all():
            raise RuntimeError(
                f"Expected finite {self.profile.action_dim}D action, got {action.shape}"
            )
        self.step += 1
        action = self._action_for_execution(action, observation)
        return action[None].astype(np.float32, copy=False), slow_update


def wire_action_for_profile(
    action: np.ndarray,
    observation: Mapping[str, Any],
    profile: StateActionProfile,
) -> np.ndarray:
    if profile == SINGLE_RIGHT_ARM_7X10:
        return expand_right_action(action, observation)
    if profile == DUAL_ARM_20X20:
        return action
    raise ValueError(f"Unsupported state/action profile: {profile.name}")


def _token(connection: dict[str, Any]) -> str | None:
    token_env = str(connection.get("token_env", "VB_ROBOT_TOKEN"))
    token = os.environ.get(token_env)
    if bool(connection.get("require_token", True)) and not token:
        raise ValueError(f"Required authentication variable is not set: {token_env}")
    return token


def validate_unqualified_runtime_mode(
    *, allow_unqualified_checkpoint: bool, auto_start: bool
) -> None:
    if allow_unqualified_checkpoint and auto_start:
        raise ValueError(
            "--allow-unqualified-checkpoint requires runtime.auto_start=false"
        )


def build_server_config(config: Mapping[str, Any], *, baseline: bool = False, deadline: bool = False) -> dict[str, Any]:
    """Build the timestamped one-step contract for the selected action basis."""
    control = config["control"]
    return {
        "policy_type": "rdp",
        "observation_profile": "rdp_vitac_224",
        "task": 0,
        "data_type": "vitac",
        "language_prompt": str(config.get("task", "pick up two tubes")),
        "control_frequency": float(control.get("control_frequency", 30.0)),
        "single_arm_mode": False,
        "no_state_obs_mode": False,
        "steps_per_inference": 1,
        "action_horizon": 1,
        "execution_protocol": ("rdp_observation_deadline_v1" if baseline and deadline
                               else "rdp_observation_step_v1" if baseline else RDP_EXECUTION_PROTOCOL),
    }


def resolve_planning_config(control: Mapping[str, Any], *, baseline: bool) -> tuple[str, float]:
    mode = control.get("planning_mode", "asynchronous" if baseline else "synchronous")
    if mode not in {"synchronous", "asynchronous"}:
        raise ValueError("control.planning_mode must be synchronous or asynchronous")
    if mode == "asynchronous" and not baseline:
        raise ValueError("Asynchronous planning currently requires a baseline checkpoint")
    frequency = control.get("ldp_inference_frequency", 6.0)
    control_frequency = float(control.get("control_frequency", 30.0))
    if (isinstance(frequency, bool) or not isinstance(frequency, Real)
            or not math.isfinite(frequency) or not 0 < frequency <= control_frequency):
        raise ValueError("control.ldp_inference_frequency must be positive and no greater than control_frequency")
    return mode, float(frequency)


def run(
    config_path: Path,
    device_override: str | None = None,
    allow_unqualified_checkpoint: bool = False,
) -> None:
    config = load_config(config_path)
    model_config = config["model"]
    connection = config["connection"]
    control = config["control"]
    runtime_config = config["runtime"]
    auto_start = bool(runtime_config.get("auto_start", False))
    validate_unqualified_runtime_mode(
        allow_unqualified_checkpoint=allow_unqualified_checkpoint,
        auto_start=auto_start,
    )
    profile = resolve_state_action_profile(
        str(model_config.get("state_action_profile", DUAL_ARM_PROFILE))
    )
    device = torch.device(device_override or str(model_config.get("device", "cuda:0")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    ldp_checkpoint = resolve_path(str(model_config["ldp_checkpoint"]))
    at_checkpoint = resolve_path(str(model_config["at_checkpoint"]))
    encoder_dir = resolve_path(str(model_config["tactile_encoder_dir"]))
    tactile_pca_path = resolve_path(str(model_config["tactile_pca_path"]))
    slow_update_interval = control["slow_update_interval"]
    missing = [path for path in (ldp_checkpoint, at_checkpoint, tactile_pca_path) if not path.is_file()]
    if not encoder_dir.is_dir():
        missing.append(encoder_dir)
    if missing:
        paths = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing RDP deployment files:\n{paths}")
    print(f"[rdp] Loading LDP: {ldp_checkpoint}")
    print(f"[rdp] Loading AT: {at_checkpoint}")
    tactile_pca = BimanualTactilePCA.from_npz(tactile_pca_path, device=device)
    policy, checkpoint_cfg = load_policy(
        ldp_checkpoint,
        at_checkpoint,
        device,
        int(model_config.get("num_inference_steps", 8)),
        tactile_pca.output_dim,
        slow_update_interval=slow_update_interval,
        profile=profile,
        artifact_verification=str(model_config.get("artifact_verification", "strict")),
        tactile_pca_path=tactile_pca_path,
        allow_unqualified_checkpoint=allow_unqualified_checkpoint,
    )
    tactile_encoder = load_tactile_resnet18(encoder_dir, device=device)
    from baseline_loading import is_baseline_config
    baseline = is_baseline_config(checkpoint_cfg)
    planning_mode, planning_frequency = resolve_planning_config(control, baseline=baseline)
    runtime_class = PickTubeRDPRuntime
    runtime_options = {}
    if baseline:
        from baseline_runtime import BaselineRDPRuntime
        runtime_class = BaselineRDPRuntime
        if planning_mode == "asynchronous":
            from async_baseline_runtime import AsyncBaselineRDPRuntime
            runtime_class = AsyncBaselineRDPRuntime
            runtime_options["inference_fps"] = planning_frequency
        execution_protocol = build_server_config(config, baseline=True,
            deadline=planning_mode == 'asynchronous')['execution_protocol']
        print('[rdp] Baseline runtime: fixed chunk base, observation-relative wire actions; '
              f'requires server {execution_protocol}')
        print(f'[rdp] Planning mode={planning_mode}; LDP request frequency={planning_frequency:g}Hz; '
              f'plan update interval={slow_update_interval} control ticks; '
              'AT uses fresh tactile input each execution step')
    rdp = runtime_class(
        policy,
        tactile_encoder,
        device,
        tactile_pca,
        slow_update_interval=slow_update_interval,
        dataset_obs_temporal_downsample_ratio=int(
            checkpoint_cfg.dataset_obs_temporal_downsample_ratio
        ),
        n_obs_steps=int(checkpoint_cfg.n_obs_steps),
        profile=profile,
        control_frequency=float(control.get("control_frequency", 30.0)),
        **runtime_options,
    )

    ack_timeout = float(connection.get("action_ack_timeout_s", 3.0))
    status_interval = float(runtime_config.get("status_interval_s", 2.0))
    max_iterations = int(runtime_config.get("max_iterations", 0))
    bridge = None
    execution_trace = None
    try:
        if planning_mode == 'asynchronous':
            from execution_trace import ExecutionTrace
            trace_dir = resolve_path(str(runtime_config.get('trace_dir', Path(__file__).parent / 'logs')))
            execution_trace = ExecutionTrace(trace_dir, {
                'ldp_checkpoint': str(ldp_checkpoint), 'at_checkpoint': str(at_checkpoint),
                'pca_path': str(tactile_pca_path), 'control': dict(control),
                'execution_protocol': 'rdp_observation_deadline_v1',
            })
            print(f'[rdp] Execution trace: {execution_trace.path}')
        bridge = RobotBridgeClient(
            address=str(connection["address"]),
            port=int(connection.get("port", 26421)),
            token=_token(connection),
            add_port=connection.get("add_port"),
            retry_interval_s=float(connection.get("retry_interval_s", 1.0)),
        )
        bridge.send_config(build_server_config(config, baseline=baseline,
            deadline=planning_mode == 'asynchronous'))
        print("[rdp] Waiting for robot warmup observation")
        _, warmup_observation = bridge.receive_observation()
        for index in range(int(runtime_config.get("warmup_runs", 2))):
            rdp.reset()
            started = time.perf_counter()
            rdp.predict(warmup_observation)
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            print(f"[rdp] Warmup {index + 1}: {(time.perf_counter() - started) * 1000:.1f}ms")
        rdp.reset()
        if not auto_start:
            input("[rdp] Ready. Press Enter to start the robot... ")
        bridge.send_state("start")

        iteration = 0
        last_status = time.monotonic()
        while max_iterations <= 0 or iteration < max_iterations:
            obs_seq, observation = bridge.receive_observation()
            started = time.perf_counter()
            policy_action, slow_update = rdp.predict(observation)
            action = wire_action_for_profile(policy_action, observation, profile)
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            inference_ms = (time.perf_counter() - started) * 1000.0
            bridge.send_action(action, obs_seq)
            receipt = None
            try:
                receipt = bridge.receive_action_ack(obs_seq, timeout=ack_timeout)
            finally:
                ack_error = sys.exc_info()[1]
                if execution_trace is not None:
                    try:
                        history = getattr(rdp, 'observation_history', [])
                        tactile = history[-1]['tactile_embedding'].detach().float().cpu().tolist() if history else None
                        recorded_receipt = receipt or getattr(bridge, 'last_action_receipt', None)
                        if recorded_receipt is not None and recorded_receipt.get('obs_seq') != obs_seq:
                            recorded_receipt = None
                        execution_trace.write({
                            'type': 'action', 'obs_seq': obs_seq,
                            'capture_timestamp': observation['observation.timestamp'],
                            'observation_state': np.asarray(observation.get(STATE_KEY, [])).tolist(),
                            'tactile_embedding': tactile,
                            'wire_action': action.tolist(), 'receipt': recorded_receipt,
                            'ack_error': str(ack_error) if ack_error is not None else None,
                            'runtime': getattr(rdp, 'last_diagnostics', {}),
                        })
                    except Exception as trace_error:
                        if ack_error is None:
                            raise
                        ack_error.add_note(f'Failed to record rejected action: {trace_error!r}')
            iteration += 1
            if receipt['status'] == 'rejected':
                print(f"[rdp] obs_seq={obs_seq} missed execution deadline; action not scheduled, requesting fresh observation")
                continue
            now = time.monotonic()
            if now - last_status >= status_interval:
                planner_detail = (
                    f" planner={rdp.planner_status} adopted_ldp_ms={rdp.last_planning_ms:.1f}"
                    f" capture_tick={rdp.last_diagnostics['capture_tick']}"
                    f" lookahead_ticks={rdp.last_diagnostics['lookahead_ticks']}"
                    if planning_mode == "asynchronous" else ""
                )
                print(
                    f"[rdp] iter={iteration} obs_seq={obs_seq} "
                    f"plan_updated={slow_update} execution_inference_ms={inference_ms:.1f} "
                    f"obs_time={observation['observation.timestamp']:.6f} "
                    f"decoder_tick={rdp.last_decoder_tick} "
                    f"ack={receipt['status']} reference={receipt['reference_source']} "
                    f"target_time={receipt['target_timestamp']:.6f}{planner_detail}"
                )
                last_status = now
    except KeyboardInterrupt:
        print("[rdp] Interrupted")
    finally:
        original_error = sys.exc_info()[1]
        cleanup_error = None
        cleanups = []
        if bridge is not None:
            cleanups.extend((lambda: bridge.send_state("stop"), bridge.close))
        cleanups.append(getattr(rdp, "close", rdp.reset))
        if execution_trace is not None:
            cleanups.append(execution_trace.close)
        for cleanup in cleanups:
            try:
                cleanup()
            except BaseException as error:
                primary = original_error or cleanup_error
                if primary is not None:
                    primary.add_note(f"RDP shutdown also failed: {error!r}")
                else:
                    cleanup_error = error
        if original_error is None and cleanup_error is not None:
            raise cleanup_error


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("configs") / "deploy_pick_tube_rdp.yaml",
    )
    parser.add_argument("--device")
    parser.add_argument(
        "--allow-unqualified-checkpoint",
        action="store_true",
        help=(
            "Skip AT/LDP release qualification and deployable filename checks. "
            "Requires runtime.auto_start=false; model compatibility and artifact "
            "pairing checks remain enabled."
        ),
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    arguments = parse_args()
    run(
        arguments.config.expanduser().resolve(),
        arguments.device,
        arguments.allow_unqualified_checkpoint,
    )
