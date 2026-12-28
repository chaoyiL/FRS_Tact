"""Map VLA-Touch checkpoint profiles to the existing bimanual robot transport."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from deploy.pi05.right_arm_adapter import expand_right_action
from deploy.pi05.right_arm_adapter import project_right_observation as _project_right


DUAL_ARM_PROFILE = "dual-arm-20x20"
SINGLE_RIGHT_ARM_PROFILE = "single-right-arm-7x10"


def project_right_observation(
    observation: Mapping[str, Any], *, black_camera0: bool = False
) -> dict[str, Any]:
    """Select raw state [7:14], retaining the original physical sensor names.

The tactile suffix is the arm index: both ``tactile_left_1`` and
``tactile_right_1`` belong to the physical right arm. The insert checkpoint
also expects a black left-camera image, unlike the pi0.5 right-arm checkpoint.
    """
    result = _project_right(observation)
    if black_camera0:
        key = "observation.images.camera0"
        if key not in observation:
            raise ValueError(f"right-arm observation is missing {key}")
        result[key] = np.zeros_like(np.asarray(observation[key]))
    return result


def project_observation(
    observation: Mapping[str, Any], contract: Mapping[str, Any]
) -> dict[str, Any]:
    """Prepare the state and named RGB/tactile streams recorded in the artifact."""
    profile = contract["state_action_profile"]
    if profile == SINGLE_RIGHT_ARM_PROFILE:
        result = project_right_observation(
            observation, black_camera0=bool(contract.get("black_camera0", False))
        )
    elif profile == DUAL_ARM_PROFILE:
        state = np.asarray(observation.get("observation.state"), dtype=np.float32)
        if state.shape != (20,) or not np.isfinite(state).all():
            raise ValueError("bimanual server state must be finite with shape (20,)")
        result = dict(observation)
        result["observation.state"] = state.copy()
    else:
        raise ValueError(f"unsupported state/action profile: {profile!r}")

    for key in (*contract["camera_keys"], *contract["tactile_keys"]):
        if key not in result:
            raise ValueError(f"robot observation is missing {key}")
        image = np.asarray(result[key])
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"{key} must be HWC RGB, got {image.shape}")
        result[key] = image.copy()
    return result


def expand_action(
    action: Any, observation: Mapping[str, Any], contract: Mapping[str, Any]
) -> np.ndarray:
    """Produce a complete float32 wire chunk, holding the unused left arm.

Each arm uses local delta xyz, the first two rotation-matrix columns, and an
absolute gripper width in metres. The reused pi0.5 adapter holds the left arm
with identity rotation columns and its current measured gripper width.
    """
    profile = contract["state_action_profile"]
    if profile not in (SINGLE_RIGHT_ARM_PROFILE, DUAL_ARM_PROFILE):
        raise ValueError(f"unsupported state/action profile: {profile!r}")
    expected = (int(contract["horizon"]), 10 if profile == SINGLE_RIGHT_ARM_PROFILE else 20)
    action = np.asarray(action, dtype=np.float32)
    if action.shape != expected or not np.isfinite(action).all():
        raise ValueError(f"model action must be finite with shape {expected}, got {action.shape}")
    if profile == SINGLE_RIGHT_ARM_PROFILE:
        return expand_right_action(action, observation)
    return np.array(action, dtype=np.float32, copy=True, order="C")
