"""Stateful tactile FRS runtime driven by a frozen JAX pi0.5 source policy."""

from __future__ import annotations

import hashlib
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from utils.tacfrs import TRSpec
from utils.tr_decoder import infer_learned_residual_gate

from .frs_config import (
    GripperHysteresisConfig,
    Task1MotionGainConfig,
    parse_cache_reverse_steps,
)
from .frs_inference.decoder import decode_actions
from .frs_inference.decoder_checkpoint import load_checkpoint as load_frs_checkpoint
from .frs_inference.encoder_checkpoint import load_tactile_encoder
from .frs_inference.encoder_config import tactile_clip_config_from_dict
from .frs_inference.preprocess import parse_image_to_unit
from .frs_inference.resnet import encode_resnet18
from .frs_inference.shared import infer_shared_actions
from .frs_inference.tactile import resolve_tactile_window, tactile_change_from_tokens
from .frs_spec import SharedFRSSpec

if TYPE_CHECKING:
    from .policy import Pi05RemotePolicy


_GRIPPER_ACTION_INDICES = (9, 19)
_POSITION_ACTION_SLICES = (slice(0, 3), slice(10, 13))
_ROTATION_ACTION_SLICES = (slice(3, 9), slice(13, 19))


def _physical_gripper_indices(robot_action_dim: int) -> tuple[int, ...]:
    if robot_action_dim == 10:
        return (9,)
    if robot_action_dim == 20:
        return (9, 19)
    raise ValueError(
        "FRS deployment supports only 10D single-arm or 20D dual-arm robot actions"
    )


@dataclass(frozen=True)
class FRSDiagnostics:
    tactile_change: float
    delta_rms: float
    max_normalized_action_abs: float
    gate_weight: float | None = None
    bypassed: bool = False
    clamped: bool = False


@dataclass(frozen=True)
class FRSChunkReady:
    chunk_id: int
    action_vla_normalized: np.ndarray
    action_vla: np.ndarray
    x_base: np.ndarray
    prediction_started_at: float
    prediction_finished_at: float
    tr_variant: str = "full"
    uses_flow: bool = True
    noise_seed: int | None = None
    noise_trial_id: str | None = None
    tr_version: str | None = None


@dataclass(frozen=True)
class FRSSteerResult:
    chunk_id: int
    request_id: int
    action_index: int
    action_vla_normalized: np.ndarray
    x_base: np.ndarray
    decoded_normalized: np.ndarray
    selected_normalized: np.ndarray
    selected_action: np.ndarray
    tactile_sequence_length: int
    diagnostics: FRSDiagnostics
    encode_started_at: float
    encode_finished_at: float
    decode_started_at: float
    decode_finished_at: float
    tactile_refresh: str = "live"
    tactile_index: int = 0
    tactile_refreshed: bool = True
    state_index: int = 0
    monotonic_time: float = 0.0
    missing_action_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class FRSConfig:
    checkpoint: Path
    tactile_encoder_checkpoint: Path
    tactile_keys: tuple[str, ...]
    tactile_window_divisor: int
    history_stride: int
    reverse_steps: int
    reverse_solver: str
    decode_steps: int
    decode_solver: str
    temporal_ensemble_coeff: float | None
    gripper_gain: tuple[float, float] | None
    verify_source_checkpoint_fingerprint: bool
    max_normalized_action_abs: float
    max_normalized_delta_rms: float
    hard_low_gate_bypass: bool = False
    max_normalized_residual_abs: float | None = None
    tactile_refresh: str = "live"
    noise_seed: int = 0
    noise_trial_id: str = "default"
    cache_reverse_steps: int | None = None


def _local_directory(value: Any, *, config_path: Path, name: str) -> Path:
    path = Path(str(value)).expanduser()
    path = (config_path.parent / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{name} directory does not exist: {path}")
    return path


def _optional_nonnegative(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be null or a finite non-negative number")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be null or a finite non-negative number")
    return parsed


def _optional_positive(value: Any, *, name: str) -> float | None:
    parsed = _optional_nonnegative(value, name=name)
    if parsed is not None and parsed <= 0:
        raise ValueError(f"{name} must be null or a finite positive number")
    return parsed


def _gripper_gain_config(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("frs.gripper_gain must be null or a mapping")
    missing = {"threshold", "gain"} - set(value)
    if missing:
        raise ValueError(f"missing frs.gripper_gain values: {sorted(missing)}")
    threshold = float(value["threshold"])
    gain = float(value["gain"])
    if not math.isfinite(threshold) or not math.isfinite(gain) or gain < 0:
        raise ValueError("frs.gripper_gain threshold/gain must be finite and gain non-negative")
    return threshold, gain


def _apply_gripper_gain(
    action: np.ndarray,
    *,
    threshold: float,
    gain: float,
) -> np.ndarray:
    if action.shape != (20,):
        raise ValueError("gripper gain requires a 20-dimensional robot action")
    adjusted = action.copy()
    indices = np.asarray((9, 19))
    adjusted[indices] = np.where(
        adjusted[indices] < threshold,
        adjusted[indices] * gain,
        adjusted[indices],
    )
    return adjusted


def _select_latched_vla_translation(
    selected: np.ndarray,
    vla_normalized: np.ndarray,
    vla_action: np.ndarray,
    latched: tuple[bool, bool],
    config: GripperHysteresisConfig,
) -> tuple[np.ndarray, tuple[bool, bool]]:
    if selected.shape not in ((20,), (32,)) or not np.isfinite(selected).all():
        raise ValueError("selected must be finite with shape (20,) or (32,)")
    if vla_normalized.shape != selected.shape or not np.isfinite(vla_normalized).all():
        raise ValueError("vla_normalized must be finite and match selected")
    if vla_action.shape != (20,) or not np.isfinite(vla_action).all():
        raise ValueError("vla_action must be finite with shape (20,)")
    if len(latched) != 2 or any(type(value) is not bool for value in latched):
        raise ValueError("gripper latch state must contain two booleans")

    protected = np.array(selected, dtype=np.float32, copy=True)
    next_latched = list(latched)
    for side_index, side in enumerate(("left", "right")):
        action_width = float(vla_action[_GRIPPER_ACTION_INDICES[side_index]])
        close = float(np.float32(getattr(config, f"{side}_close_threshold")))
        reopen = float(np.float32(getattr(config, f"{side}_reopen_threshold")))
        if next_latched[side_index]:
            if action_width >= reopen:
                next_latched[side_index] = False
        elif action_width <= close:
            next_latched[side_index] = True
        if next_latched[side_index]:
            position = _POSITION_ACTION_SLICES[side_index]
            protected[position] = vla_normalized[position]
    return protected, (bool(next_latched[0]), bool(next_latched[1]))


def _apply_task1_motion_gain(
    action: np.ndarray,
    *,
    latched: tuple[bool, bool],
    config: Task1MotionGainConfig,
) -> np.ndarray:
    if action.shape != (20,) or not np.isfinite(action).all():
        raise ValueError("task1 motion gain requires a finite 20D robot action")
    adjusted = np.array(action, dtype=np.float32, copy=True)
    for side_index, is_latched in enumerate(latched):
        if is_latched:
            gain = config.translation_gain
        elif side_index == 1:
            gain = config.right_approach_translation_gain
        else:
            gain = config.approach_translation_gain
        adjusted[_POSITION_ACTION_SLICES[side_index]] *= gain
        if not is_latched or config.rotation_gain == 1.0:
            continue
        rotation_slice = _ROTATION_ACTION_SLICES[side_index]
        rotation_6d = np.asarray(adjusted[rotation_slice], dtype=np.float64)
        first = rotation_6d[:3]
        second = rotation_6d[3:]
        first_norm = float(np.linalg.norm(first))
        if first_norm <= 1e-8:
            raise ValueError("task1 rotation gain received a degenerate 6D rotation")
        first_unit = first / first_norm
        second_orthogonal = second - np.dot(first_unit, second) * first_unit
        second_norm = float(np.linalg.norm(second_orthogonal))
        if second_norm <= 1e-8:
            raise ValueError("task1 rotation gain received a degenerate 6D rotation")
        second_unit = second_orthogonal / second_norm
        matrix = np.stack(
            (first_unit, second_unit, np.cross(first_unit, second_unit)),
            axis=-1,
        )
        scaled_matrix = Rotation.from_rotvec(
            Rotation.from_matrix(matrix).as_rotvec() * config.rotation_gain
        ).as_matrix()
        adjusted[rotation_slice] = np.concatenate(
            (scaled_matrix[:, 0], scaled_matrix[:, 1])
        )
    return adjusted


def parse_frs_config(raw: Mapping[str, Any], *, config_path: Path) -> FRSConfig:
    deprecated = {"gate_tau", "gate_temperature"}.intersection(raw)
    if deprecated:
        raise ValueError(f"deprecated deployment Gate values: {sorted(deprecated)}")
    required = {
        "checkpoint",
        "tactile_encoder_checkpoint",
        "tactile_keys",
        "tactile_window_divisor",
        "reverse_steps",
        "reverse_solver",
        "decode_steps",
        "decode_solver",
    }
    missing = required - set(raw)
    if missing:
        raise ValueError(f"missing FRS config values: {sorted(missing)}")
    keys = raw["tactile_keys"]
    if (
        not isinstance(keys, list | tuple)
        or not keys
        or any(not isinstance(key, str) or not key for key in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("frs.tactile_keys must be a non-empty unique list of strings")
    divisor = int(raw["tactile_window_divisor"])
    stride = int(raw.get("history_stride", 1))
    reverse_steps = int(raw["reverse_steps"])
    decode_steps = int(raw["decode_steps"])
    if min(divisor, stride, reverse_steps, decode_steps) <= 0:
        raise ValueError("FRS divisor/stride/reverse_steps/decode_steps must be positive")
    reverse_solver = str(raw["reverse_solver"])
    decode_solver = str(raw["decode_solver"])
    if reverse_solver not in {"euler", "fireflow", "slerpflow"}:
        raise ValueError("frs.reverse_solver must be euler, fireflow, or slerpflow")
    if decode_solver not in {"euler", "fireflow"}:
        raise ValueError("frs.decode_solver must be euler or fireflow")
    max_abs = float(raw.get("max_normalized_action_abs", 8.0))
    max_delta = float(raw.get("max_normalized_delta_rms", 4.0))
    if not math.isfinite(max_abs) or not math.isfinite(max_delta) or min(max_abs, max_delta) <= 0:
        raise ValueError("FRS normalized-action safety limits must be finite and positive")
    hard_low_gate_bypass = raw.get("hard_low_gate_bypass", False)
    if type(hard_low_gate_bypass) is not bool:
        raise ValueError("frs.hard_low_gate_bypass must be a boolean")
    tactile_refresh = raw.get("tactile_refresh", "live")
    if tactile_refresh not in ("live", "frozen", "every_6"):
        raise ValueError("frs.tactile_refresh must be live, frozen, or every_6")
    noise_seed = raw.get("noise_seed", 0)
    if isinstance(noise_seed, bool) or not isinstance(noise_seed, int) or noise_seed < 0:
        raise ValueError("frs.noise_seed must be a non-negative integer")
    noise_trial_id = raw.get("noise_trial_id", "default")
    if not isinstance(noise_trial_id, str) or not noise_trial_id:
        raise ValueError("frs.noise_trial_id must be a non-empty string")
    return FRSConfig(
        tactile_refresh=tactile_refresh,
        noise_seed=noise_seed,
        noise_trial_id=noise_trial_id,
        checkpoint=_local_directory(raw["checkpoint"], config_path=config_path, name="FRS checkpoint"),
        tactile_encoder_checkpoint=_local_directory(
            raw["tactile_encoder_checkpoint"],
            config_path=config_path,
            name="tactile encoder checkpoint",
        ),
        tactile_keys=tuple(keys),
        tactile_window_divisor=divisor,
        history_stride=stride,
        reverse_steps=reverse_steps,
        cache_reverse_steps=parse_cache_reverse_steps(raw),
        reverse_solver=reverse_solver,
        decode_steps=decode_steps,
        decode_solver=decode_solver,
        temporal_ensemble_coeff=_optional_nonnegative(
            raw.get("temporal_ensemble_coeff"),
            name="frs.temporal_ensemble_coeff",
        ),
        gripper_gain=_gripper_gain_config(raw.get("gripper_gain")),
        verify_source_checkpoint_fingerprint=bool(raw.get("verify_source_checkpoint_fingerprint", False)),
        max_normalized_action_abs=max_abs,
        max_normalized_delta_rms=max_delta,
        hard_low_gate_bypass=hard_low_gate_bypass,
        max_normalized_residual_abs=_optional_positive(
            raw.get("max_normalized_residual_abs"),
            name="frs.max_normalized_residual_abs",
        ),
    )


def _checkpoint_fingerprint(checkpoint_dir: Path) -> str:
    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    if checkpoint_dir.name == "params":
        checkpoint_dir = checkpoint_dir.parent
    params_dir = checkpoint_dir / "params"
    if not params_dir.is_dir():
        raise FileNotFoundError(f"pi0.5 checkpoint has no params directory: {checkpoint_dir}")
    candidates = sorted(path for path in params_dir.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in candidates:
        stat = path.stat()
        digest.update(str(path.relative_to(checkpoint_dir)).encode())
        digest.update(f":{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _source_cache_configurations(extra: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    cache = extra.get("cache_configuration")
    if not isinstance(cache, Mapping):
        raise ValueError("FRS checkpoint is missing extra_metadata.cache_configuration")
    sources = cache.get("sources")
    if sources is None:
        return (cache,)
    if not isinstance(sources, Sequence) or not sources:
        raise ValueError("FRS checkpoint cache_configuration.sources is invalid")
    output = []
    for source in sources:
        configuration = source.get("configuration") if isinstance(source, Mapping) else None
        if not isinstance(configuration, Mapping):
            raise ValueError("FRS checkpoint contains an invalid source cache configuration")
        output.append(configuration)
    return tuple(output)


def _require_equal(actual: Any, expected: Any, name: str) -> None:
    matches = (
        math.isclose(float(actual), expected, rel_tol=1e-7, abs_tol=1e-9)
        if isinstance(expected, float)
        else actual == expected
    )
    if not matches:
        raise ValueError(f"FRS checkpoint mismatch for {name}: {actual!r} != {expected!r}")


def _checkpoint_gate_contract(
    extra: Mapping[str, Any],
) -> tuple[float, float, float]:
    try:
        tau = float(extra["gate_tau"])
        temperature = float(extra["gate_temperature"])
        low_threshold = float(extra["low_gate_threshold"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "single-arm FRS checkpoint is missing a valid gate_tau, "
            "gate_temperature, or low_gate_threshold"
        ) from error
    if not all(math.isfinite(value) for value in (tau, temperature, low_threshold)):
        raise ValueError("single-arm FRS checkpoint gate metadata must be finite")
    if not 0.0 <= tau <= 1.0:
        raise ValueError("single-arm FRS checkpoint gate_tau must be in [0, 1]")
    if temperature <= 0.0:
        raise ValueError("single-arm FRS checkpoint gate_temperature must be positive")
    if not 0.0 <= low_threshold <= 1.0:
        raise ValueError("single-arm FRS checkpoint low_gate_threshold must be in [0, 1]")
    return tau, temperature, low_threshold


def _gate_weight(change: float, *, tau: float, temperature: float) -> float:
    scaled = (float(change) - tau) / temperature
    if scaled >= 0.0:
        return 1.0 / (1.0 + math.exp(-scaled))
    exp_scaled = math.exp(scaled)
    return exp_scaled / (1.0 + exp_scaled)


class TactileHistory:
    """Fixed-size, training-equivalent tactile history with clamped early frames."""

    def __init__(self, *, window: int, stride: int, token_shape: tuple[int, int]) -> None:
        if window <= 0 or stride <= 0:
            raise ValueError("window and stride must be positive")
        self.window = int(window)
        self.stride = int(stride)
        self.token_shape = token_shape
        self._frames: deque[np.ndarray] = deque(maxlen=(window - 1) * stride + 1)

    def _copy(self, tokens: Any) -> np.ndarray:
        array = np.asarray(tokens, dtype=np.float32)
        if array.shape != self.token_shape or not np.isfinite(array).all():
            raise ValueError(f"invalid tactile tokens: expected {self.token_shape}, got {array.shape}")
        return np.array(array, copy=True)

    def reset(self, tokens: Any) -> None:
        self._frames = deque((self._copy(tokens),), maxlen=self._frames.maxlen)

    def append(self, tokens: Any) -> None:
        self._frames.append(self._copy(tokens))

    def window_tokens(self) -> np.ndarray:
        if not self._frames:
            raise RuntimeError("tactile history is not initialized")
        frames = tuple(self._frames)
        current = len(frames) - 1
        indices = [max(0, current - offset * self.stride) for offset in reversed(range(self.window))]
        return np.stack([frames[index] for index in indices], axis=0)


class FRSRuntime:
    """Validate FRS provenance and serve per-action tactile steering requests."""

    def __init__(
        self,
        raw_config: Mapping[str, Any],
        *,
        spec: TRSpec,
        config_path: Path,
        policy: Pi05RemotePolicy,
        source_sample_steps: int,
        gripper_hysteresis: GripperHysteresisConfig | None,
        task: int = 0,
        task1_motion_gain: Task1MotionGainConfig | None = None,
    ) -> None:
        self.policy = policy
        self.spec = spec
        self.shared_source_name: str | None = None
        self.active_wrists: tuple[str, ...] = ()
        if task == 1 and gripper_hysteresis is None:
            raise ValueError("task 1 requires VLA translation thresholds")
        self.gripper_hysteresis = gripper_hysteresis
        if isinstance(task, bool) or not isinstance(task, int) or task not in (0, 1):
            raise ValueError("task must be 0 or 1")
        self.task = task
        if policy.config.robot_action_dim == 10 and task != 0:
            raise ValueError("single-right-arm FRS deployment requires task=0")
        self._gripper_action_indices = _physical_gripper_indices(
            policy.config.robot_action_dim
        )
        if policy.config.robot_action_dim != spec.num_arms * 10:
            raise ValueError("TacFRS num_arms does not match the policy robot action width")
        self._vla_gripper_action_indices = (
            self._gripper_action_indices if spec.output_dim_per_arm == 9 else ()
        )
        if task == 1 and task1_motion_gain is None:
            raise ValueError("task1_motion_gain is required when task is 1")
        self.task1_motion_gain = (
            Task1MotionGainConfig(
                approach_translation_gain=1.0,
                right_approach_translation_gain=1.0,
                translation_gain=1.0,
                rotation_gain=1.0,
            )
            if task1_motion_gain is None
            else task1_motion_gain
        )
        self.config = parse_frs_config(raw_config, config_path=config_path)
        if self.config.tactile_refresh != "live" and (not spec.aligned or spec.tr_variant != "full"):
            raise ValueError("non-live tactile refresh requires TR-07 full")
        if self.config.tactile_keys != spec.tactile_keys:
            raise ValueError("frs.tactile_keys do not match the TacFRS arm contract")
        if self.config.hard_low_gate_bypass and not spec.supports_low_gate_bypass:
            raise ValueError("frs.hard_low_gate_bypass requires single-arm TR-04 or tactile-conditioned TR-07")
        self.model, self.metadata = load_frs_checkpoint(self.config.checkpoint, spec=spec)
        self.encoder = load_tactile_encoder(self.config.tactile_encoder_checkpoint)
        encoder_config = tactile_clip_config_from_dict(self.encoder.metadata["tactile_clip_config"])
        self.embedding_dim = int(encoder_config.embedding_dim)
        self.image_size = int(encoder_config.tactile_image_size)
        if "tactile_resnet" not in self.encoder.params:
            raise KeyError("tactile encoder checkpoint is missing tactile_resnet params")

        def encode_external(params: Any, images: jax.Array) -> jax.Array:
            embeddings, _ = encode_resnet18(
                params,
                images,
                train=False,
                embedding_dim=self.embedding_dim,
            )
            return embeddings

        self._encode_tactile = jax.jit(encode_external)
        self._validate_contract(source_sample_steps=source_sample_steps)
        decoder = self.model.config
        self.history = TactileHistory(
            window=int(decoder.tactile_window),
            stride=self.config.history_stride,
            token_shape=(len(self.config.tactile_keys), self.embedding_dim),
        )
        self.baseline: np.ndarray | None = None
        self._episode_baseline: np.ndarray | None = None
        self._vla_translation_latched = (False, False)
        self._clear_chunk_state()

    @property
    def tactile_keys(self) -> tuple[str, ...]:
        return self.config.tactile_keys

    def _validate_contract(self, *, source_sample_steps: int) -> None:
        decoder = self.model.config
        pc = self.policy.config
        _require_equal(decoder.action_horizon, pc.action_horizon, "action_horizon")
        _require_equal(decoder.resnet_embedding_dim, self.embedding_dim, "embedding_dim")
        if decoder.state_conditioning:
            _require_equal(decoder.state_dim, pc.state_dim, "state_dim")
        expected_window = resolve_tactile_window(
            action_horizon=pc.action_horizon,
            window_divisor=self.config.tactile_window_divisor,
        )
        _require_equal(decoder.tactile_window, expected_window, "tactile_window")
        extra = self.metadata.get("extra_metadata")
        if not isinstance(extra, Mapping):
            raise ValueError("FRS checkpoint is missing extra_metadata")
        if isinstance(self.spec, SharedFRSSpec):
            self._validate_shared_source(extra)
            self._gate_contract = None
            return
        _require_equal(decoder.num_tactile_tokens, len(self.config.tactile_keys), "tactile tokens")
        _require_equal(extra.get("action_dim"), pc.action_dim, "cached VLA action_dim")
        self._gate_contract = (
            _checkpoint_gate_contract(extra) if self.spec.supports_low_gate_bypass else None
        )
        if self.config.hard_low_gate_bypass and self._gate_contract is None:
            raise ValueError(
                "frs.hard_low_gate_bypass requires a single-arm TR-04 or tactile-conditioned TR-07 checkpoint"
            )
        learned_residual = self.spec.residual
        if learned_residual:
            _require_equal(
                float(getattr(decoder, "residual_bound", float("nan"))),
                float(extra["residual_bound"]),
                "decoder residual_bound",
            )
        _require_equal(int(extra.get("history_stride", 0)), self.config.history_stride, "history_stride")
        _require_equal(
            extra.get("tactile_window_divisor"), self.config.tactile_window_divisor,
            "tactile_window_divisor",
        )
        deployed_fingerprint = None
        if self.config.verify_source_checkpoint_fingerprint:
            deployed_fingerprint = _checkpoint_fingerprint(self.policy.checkpoint)
        cache_steps = self.config.cache_reverse_steps or self.config.reverse_steps
        for index, source in enumerate(_source_cache_configurations(extra)):
            prefix = f"cache source {index}"
            _require_equal(source.get("base_model"), "pi0.5", f"{prefix} base_model")
            _require_equal(
                int(source.get("model_sample_steps", 0)), source_sample_steps, f"{prefix} sample_steps"
            )
            _require_equal(
                int(source.get("reverse_steps", 0)), cache_steps, f"{prefix} reverse_steps"
            )
            _require_equal(
                source.get("reverse_solver"), self.config.reverse_solver, f"{prefix} reverse_solver"
            )
            _require_equal(source.get("norm_stats_asset_id"), pc.asset_id, f"{prefix} norm asset")
            _require_equal(
                bool(source.get("use_quantile_norm", False)), pc.use_quantile_norm, f"{prefix} norm mode"
            )
            if deployed_fingerprint is not None:
                _require_equal(
                    source.get("checkpoint_fingerprint"), deployed_fingerprint, f"{prefix} checkpoint"
                )
        if cache_steps != self.config.reverse_steps:
            print(f"[FRS] {self.config.reverse_solver} deployment steps={self.config.reverse_steps}, "
                  f"training cache steps={cache_steps}")

    def _validate_shared_source(self, extra: Mapping[str, Any]) -> None:
        """Bind the shared decoder to exactly one frozen source in its manifest."""
        if self.config.hard_low_gate_bypass or self.config.verify_source_checkpoint_fingerprint:
            raise ValueError("shared-v1 does not support gate bypass or source fingerprints")
        training = extra.get("training_configuration")
        if not isinstance(training, Mapping):
            raise ValueError("shared FRS checkpoint is missing training_configuration")
        for key, expected in (
            ("history_stride", self.config.history_stride),
            ("tactile_window", self.model.config.tactile_window),
            ("aux_decode_steps", self.config.decode_steps),
            ("decode_solver", self.config.decode_solver),
        ):
            _require_equal(training.get(key), expected, f"shared training {key}")

        # Training and deployment roots differ. Keep the configured name even
        # when a local symlink points to a renamed copy of the same source.
        checkpoint = Path(self.policy.config.checkpoint)
        if checkpoint.name == "params":
            checkpoint = checkpoint.parent
        sources = extra.get("sources")
        if not isinstance(sources, list):
            raise ValueError("shared FRS checkpoint is missing sources")
        matches = [
            source for source in sources
            if isinstance(source, Mapping)
            and source.get("norm_stats_asset_id") == self.policy.config.asset_id
            and Path(str(source.get("checkpoint", ""))).name == checkpoint.name
        ]
        if len(matches) != 1:
            raise ValueError(
                "shared FRS source must uniquely match the Pi0.5 checkpoint and norm asset; "
                f"got {checkpoint.name!r}, {self.policy.config.asset_id!r}"
            )
        source = matches[0]
        wrists = tuple(source.get("active_wrists", ()))
        if not wrists or len(set(wrists)) != len(wrists) or set(wrists) - {"left", "right"}:
            raise ValueError(f"invalid shared FRS active_wrists: {wrists!r}")
        if self.spec.num_arms == 1:
            _require_equal(wrists, ("right",), "native 10D active_wrists")
        self.active_wrists = wrists
        self.shared_source_name = str(source["name"])

    def resolved_tactile_window(self) -> int:
        return resolve_tactile_window(
            action_horizon=self.policy.config.action_horizon,
            window_divisor=self.config.tactile_window_divisor,
        )

    def _prepare_tactile(self, image: Any) -> np.ndarray:
        return parse_image_to_unit(image, image_size=self.image_size)[None, ...]

    def _encode_observation(self, observation: Mapping[str, Any]) -> np.ndarray:
        missing = [key for key in self.config.tactile_keys if key not in observation]
        if missing:
            raise ValueError(f"robot observation is missing tactile keys: {missing}")
        images = np.concatenate(
            [self._prepare_tactile(observation[key]) for key in self.config.tactile_keys],
            axis=0,
        )
        embeddings = self._encode_tactile(
            self.encoder.params["tactile_resnet"],
            jnp.asarray(images, dtype=jnp.float32),
        )
        return np.asarray(jax.device_get(embeddings), dtype=np.float32)

    def _normalized_state(self, observation: Mapping[str, Any]) -> jax.Array | None:
        if not self.model.config.state_conditioning:
            return None
        if "observation.state" not in observation:
            raise ValueError("robot observation is missing observation.state")
        state = np.asarray(observation["observation.state"], dtype=np.float32)[None, :]
        normalized = self.policy.normalize_state(state)
        expected = (1, int(self.model.config.state_dim))
        if normalized.shape != expected or not np.isfinite(np.asarray(normalized)).all():
            raise ValueError(f"normalized FRS state must be finite with shape {expected}")
        return normalized

    def _uses_learned_residual_gate(self) -> bool:
        return self.spec.residual

    def _decode_action_chunk(
        self,
        x_base: Any,
        tactile: Any,
        *,
        state: jax.Array | None,
        plan: jax.Array | None = None,
    ) -> jax.Array:
        kwargs: dict[str, Any] = {}
        if plan is not None:
            kwargs["plan"] = plan
        if state is not None:
            kwargs["state"] = state
        return decode_actions(
            self.model,
            x_base,
            tactile,
            num_steps=self.config.decode_steps,
            solver=self.config.decode_solver,
            **kwargs,
        )

    def _infer_action_chunk(
        self,
        x_base: Any,
        tactile: Any,
        *,
        frozen_endpoint: Any,
        state: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
        if isinstance(self.spec, SharedFRSSpec):
            # Map the full native latent before TR channel selection. Grippers
            # are restored by _validated_decoded, as in the 9D TR paths.
            decoded = infer_shared_actions(
                self.model, x_base, tactile,
                active_wrists=self.active_wrists,
                predicted_action=frozen_endpoint,
                num_steps=self.config.decode_steps,
                solver=self.config.decode_solver,
            )
            return decoded, None, None
        indices = jnp.asarray(self.spec.indices, dtype=jnp.int32)
        endpoint = jnp.asarray(frozen_endpoint, dtype=jnp.float32)
        compact_endpoint = jnp.take(endpoint, indices, axis=-1)
        if not self.spec.uses_tactile:
            tactile = None
        if self._uses_learned_residual_gate():
            assert self._episode_baseline is not None
            executed, residual, gate_logits = infer_learned_residual_gate(
                self.model,
                compact_endpoint,
                tactile,
                jnp.asarray(self._episode_baseline[None, ...], dtype=jnp.float32),
                state=state,
            )
        elif not self.spec.uses_flow:
            executed = self.model.predict_direct_residual(compact_endpoint, tactile, state, None)
            residual, gate_logits = None, None
        else:
            compact_base = jnp.take(jnp.asarray(x_base, dtype=jnp.float32), indices, axis=-1)
            kwargs = {"state": state}
            if self.spec.uses_plan_condition:
                kwargs["plan"] = compact_endpoint
            executed = self._decode_action_chunk(compact_base, tactile, **kwargs)
            residual, gate_logits = None, None
        if executed.shape != compact_endpoint.shape:
            raise ValueError(
                f"TacFRS compact output must have shape {compact_endpoint.shape}, got {executed.shape}"
            )
        if self.spec.predicts_delta:
            executed = compact_endpoint + executed
        return endpoint.at[..., indices].set(executed), residual, gate_logits

    @staticmethod
    def _readonly(value: Any) -> np.ndarray:
        array = np.array(jax.device_get(value), dtype=np.float32, copy=True)
        array.setflags(write=False)
        return array

    @staticmethod
    def _public(value: Any) -> np.ndarray:
        array = np.asarray(jax.device_get(value), dtype=np.float32)
        return np.frombuffer(array.tobytes(order="C"), dtype=np.float32).reshape(array.shape)

    def _model_chunk(self, value: Any, *, name: str) -> np.ndarray:
        array = self._readonly(value)
        expected = (1, self.policy.config.action_horizon, self.policy.config.action_dim)
        if array.shape != expected or not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite with shape {expected}, got {array.shape}")
        return array

    def _clear_chunk_state(self) -> None:
        self._active_chunk_id: int | None = None
        self._action_vla_normalized: np.ndarray | None = None
        self._action_vla: np.ndarray | None = None
        self._x_base: np.ndarray | None = None
        self._x_base_device: jax.Array | None = None
        self._request_results: dict[int, tuple[int, int, bytes, FRSSteerResult]] = {}
        self._last_action_index: int | None = None
        self._visible_tactile: np.ndarray | None = None
        self._visible_tactile_index: int | None = None
        self._visible_refresh_bucket: int | None = None
        self.last_diagnostics: FRSDiagnostics | None = None
        self.last_vla_normalized: np.ndarray | None = None
        self.last_frs_normalized: np.ndarray | None = None
        self.last_gate_probability: float | None = None
        self.last_bounded_residual: np.ndarray | None = None

    def reset_episode(self, initial_observation: Mapping[str, Any]) -> None:
        baseline = self._readonly(self._encode_observation(initial_observation))
        history = TactileHistory(
            window=self.history.window,
            stride=self.history.stride,
            token_shape=self.history.token_shape,
        )
        history.reset(baseline)
        self._episode_baseline = baseline
        self.baseline = self._readonly(baseline)
        self.history = history
        self._vla_translation_latched = (False, False)
        self._clear_chunk_state()

    def _reverse_or_vla_base(
        self,
        observation: Mapping[str, Any],
        task: str,
        normalized: Any,
        *,
        noise_key: str = "warmup",
    ) -> Any:
        if self.spec.tr_variant == "random_action_cond":
            # A separate, reproducible stream for each trial and chunk.  Only
            # compact TR channels contain noise; padding never enters the model.
            material = f"tacfrs-noise:{self.config.noise_seed}:{self.config.noise_trial_id}:{noise_key}".encode()
            seed = int.from_bytes(hashlib.sha256(material).digest()[:16], "little")
            result = np.zeros(np.shape(normalized), dtype=np.float32)
            indices = np.asarray(self.spec.indices, dtype=np.intp)
            noise = np.random.default_rng(seed).standard_normal(result.shape[:-1] + (len(indices),), dtype=np.float32)
            result[..., indices] = noise
            return result
        if not self.spec.uses_reverse:
            return normalized
        return self.policy.reverse_action_chunk(
            observation,
            task,
            normalized,
            num_steps=self.config.reverse_steps,
            solver=self.config.reverse_solver,
        )

    def warmup(
        self,
        observation: Mapping[str, Any],
        task: str,
        *,
        seed: int,
        sample_steps: int,
    ) -> None:
        if self._episode_baseline is None:
            raise RuntimeError("reset_episode must be called before warmup")
        normalized = self.policy.predict_action_chunk(observation, task, seed=seed, num_steps=sample_steps)
        x_base = self._reverse_or_vla_base(observation, task, normalized)
        state = self._normalized_state(observation)
        decoded, _, _ = self._infer_action_chunk(
            x_base,
            jnp.asarray(self.history.window_tokens()[None, ...]),
            frozen_endpoint=normalized,
            state=state,
        )
        jax.block_until_ready(decoded)

    def begin_chunk(
        self,
        chunk_id: int,
        observation: Mapping[str, Any],
        task: str,
        *,
        seed: int,
        num_steps: int,
    ) -> FRSChunkReady:
        if self._episode_baseline is None:
            raise RuntimeError("reset_episode must be called before begin_chunk")
        if self._active_chunk_id is not None:
            raise RuntimeError(f"active chunk {self._active_chunk_id} must be ended first")
        started = time.time()
        normalized = self.policy.predict_action_chunk(observation, task, seed=seed, num_steps=num_steps)
        x_base = self._reverse_or_vla_base(observation, task, normalized, noise_key=f"chunk:{chunk_id}")
        normalized_array = self._model_chunk(normalized, name="normalized pi0.5 actions")
        x_base_array = self._model_chunk(x_base, name="reverse-flow base")
        robot_actions = self._readonly(self.policy.unnormalize_actions(normalized_array))
        expected_robot = (
            1,
            self.policy.config.action_horizon,
            self.policy.config.robot_action_dim,
        )
        if robot_actions.shape != expected_robot:
            raise ValueError(f"robot action chunk must have shape {expected_robot}")
        self._clear_chunk_state()
        self._active_chunk_id = chunk_id
        self._action_vla_normalized = normalized_array
        self._action_vla = robot_actions
        self._x_base = x_base_array
        self._x_base_device = jnp.asarray(x_base_array, dtype=jnp.float32)
        return FRSChunkReady(
            chunk_id=chunk_id,
            action_vla_normalized=self._public(normalized_array),
            action_vla=self._public(robot_actions),
            x_base=self._public(x_base_array),
            prediction_started_at=started,
            prediction_finished_at=time.time(),
            tr_version=self.spec.tr_version,
            tr_variant=self.spec.tr_variant,
            uses_flow=self.spec.uses_flow,
            noise_seed=self.config.noise_seed if self.spec.uses_plan_condition else None,
            noise_trial_id=self.config.noise_trial_id if self.spec.uses_plan_condition else None,
        )

    def _require_active(self, chunk_id: int) -> None:
        if self._active_chunk_id is None:
            raise RuntimeError("FRS has no active chunk")
        if chunk_id != self._active_chunk_id:
            raise ValueError(f"chunk id {chunk_id} does not match active {self._active_chunk_id}")

    def end_chunk(self, chunk_id: int) -> None:
        self._require_active(chunk_id)
        self._clear_chunk_state()

    def _payload_hash(self, observation: Mapping[str, Any]) -> bytes:
        digest = hashlib.sha256()
        for key in (*self.config.tactile_keys, "observation.state"):
            if key not in observation:
                raise ValueError(f"robot observation is missing key: {key}")
            value = np.ascontiguousarray(np.asarray(observation[key]))
            digest.update(key.encode())
            digest.update(value.dtype.str.encode())
            digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
            digest.update(value.tobytes(order="C"))
        return digest.digest()

    def _validated_decoded(self, decoded: Any) -> tuple[np.ndarray, float, float, bool]:
        assert self._action_vla_normalized is not None
        array = np.asarray(jax.device_get(decoded), dtype=np.float32)
        expected = (1, self.policy.config.action_horizon, self.policy.config.action_dim)
        if array.shape != expected:
            raise ValueError(f"FRS output must be finite with shape {expected}, got {array.shape}")
        safety_width = int(self.policy.config.robot_action_dim)
        array = np.array(array, copy=True)
        if array.shape[-1] > safety_width:
            array[..., safety_width:] = self._action_vla_normalized[..., safety_width:]
        if self._vla_gripper_action_indices:
            array[..., self._vla_gripper_action_indices] = self._action_vla_normalized[
                ..., self._vla_gripper_action_indices
            ]
        if not np.isfinite(array).all():
            raise ValueError(f"FRS output must be finite with shape {expected}, got {array.shape}")
        residual_clamped = False
        residual_limit = getattr(self.config, "max_normalized_residual_abs", None)
        if residual_limit is not None:
            arm_indices = self.spec.indices
            residual = (
                array[..., arm_indices]
                - self._action_vla_normalized[..., arm_indices]
            )
            residual_clamped = bool(np.any(np.abs(residual) > residual_limit))
            array[..., arm_indices] = self._action_vla_normalized[..., arm_indices] + np.clip(
                residual,
                -residual_limit,
                residual_limit,
            )
        physical = array[..., :safety_width]
        vla_physical = self._action_vla_normalized[..., :safety_width]
        delta = float(np.sqrt(np.mean(np.square(physical - vla_physical))))
        max_abs = float(np.max(np.abs(physical)))
        if max_abs > self.config.max_normalized_action_abs:
            raise ValueError(
                f"FRS normalized action safety limit exceeded: {max_abs:.4f} > "
                f"{self.config.max_normalized_action_abs:.4f}"
            )
        if delta > self.config.max_normalized_delta_rms:
            raise ValueError(
                f"FRS normalized delta safety limit exceeded: {delta:.4f} > "
                f"{self.config.max_normalized_delta_rms:.4f}"
            )
        return array, delta, max_abs, residual_clamped

    def steer_action(
        self,
        chunk_id: int,
        request_id: int,
        observation: Mapping[str, Any],
        action_index: int,
    ) -> FRSSteerResult:
        tactile_hash = self._payload_hash(observation)
        cached = self._request_results.get(request_id)
        if cached is not None:
            cached_chunk, cached_index, cached_hash, result = cached
            if (chunk_id, action_index, tactile_hash) != (
                cached_chunk,
                cached_index,
                cached_hash,
            ):
                raise ValueError(f"conflicting duplicate FRS request id {request_id}")
            return result
        self._require_active(chunk_id)
        horizon = self.policy.config.action_horizon
        if not isinstance(action_index, int) or isinstance(action_index, bool):
            raise ValueError("action_index must be an integer")
        if not 0 <= action_index < horizon:
            raise ValueError(f"action_index is outside [0,{horizon}): {action_index}")
        if self._last_action_index is not None and action_index <= self._last_action_index:
            raise ValueError("unique FRS requests must have strictly increasing action_index")
        assert self._episode_baseline is not None
        assert self._action_vla_normalized is not None
        assert self._action_vla is not None
        assert self._x_base is not None
        assert self._x_base_device is not None

        encode_started = time.time()
        current = self._readonly(self._encode_observation(observation))
        self.history.append(current)
        refresh_mode = self.config.tactile_refresh
        bucket = action_index // 6 if refresh_mode == "every_6" else action_index
        refreshed = (
            self._visible_tactile is None
            or refresh_mode == "live"
            or (refresh_mode == "every_6" and bucket != self._visible_refresh_bucket)
        )
        if refreshed:
            self._visible_tactile = self.history.window_tokens().copy()
            self._visible_tactile_index = action_index
            self._visible_refresh_bucket = bucket
        tactile = jnp.asarray(self._visible_tactile[None, ...], dtype=jnp.float32)
        # 刷新消融中的 Gate 与解码器只看同一份可见触觉。
        change = tactile_change_from_tokens(self._visible_tactile[None, -1], self._episode_baseline[None, ...])
        encode_finished = time.time()
        extra = self.metadata.get("extra_metadata")
        gate_contract = self._gate_contract
        gate_weight = None
        low_gate_bypassed = False
        if gate_contract is not None:
            tau, temperature, low_threshold = gate_contract
            gate_weight = _gate_weight(
                float(change[0]),
                tau=tau,
                temperature=temperature,
            )
            low_gate_bypassed = bool(
                self.config.hard_low_gate_bypass and gate_weight <= low_threshold
            )
        decode_started = time.time()
        residual_clamped = False
        learned_residual_array: np.ndarray | None = None
        if low_gate_bypassed:
            decoded_array = np.array(self._action_vla_normalized, copy=True)
            delta = 0.0
            max_abs = float(
                np.max(
                    np.abs(
                        decoded_array[..., : self.policy.config.robot_action_dim]
                    )
                )
            )
        else:
            state = self._normalized_state(observation)
            decoded, learned_residual, learned_gate_logits = self._infer_action_chunk(
                self._x_base_device,
                tactile,
                frozen_endpoint=self._action_vla_normalized,
                state=state,
            )
            if learned_residual is not None and learned_gate_logits is not None:
                residual_array = np.asarray(
                    jax.device_get(learned_residual), dtype=np.float32
                )
                learned_residual_array = residual_array
                expected_residual = self._action_vla_normalized.shape[:-1] + (self.spec.action_dim,)
                if (
                    residual_array.shape != expected_residual
                    or not np.isfinite(residual_array).all()
                ):
                    raise ValueError(
                        "learned FRS residual must be finite with shape "
                        f"{expected_residual}, got {residual_array.shape}"
                    )
                residual_bound = float(extra["residual_bound"])
                if float(np.max(np.abs(residual_array))) > residual_bound + 1e-6:
                    raise ValueError("learned FRS residual exceeded checkpoint residual_bound")
                logits_array = np.asarray(
                    jax.device_get(learned_gate_logits), dtype=np.float32
                )
                if logits_array.shape != (1, 1) or not np.isfinite(logits_array).all():
                    raise ValueError("learned FRS Gate logits must be finite with shape (1, 1)")
                gate_weight = _gate_weight(
                    float(logits_array[0, 0]), tau=0.0, temperature=1.0
                )
            decoded_array, delta, max_abs, residual_clamped = self._validated_decoded(decoded)
        decode_finished = time.time()
        selected = decoded_array[0, action_index]
        # TR-07 的第 k 行由当前观测监督。旧请求的同列预测不参与该行的执行。
        if (
            not self.spec.aligned
            and not low_gate_bypassed
            and self.config.temporal_ensemble_coeff is not None
        ):
            candidates = [
                item.decoded_normalized[0, action_index] for *_, item in self._request_results.values()
            ]
            candidates.append(selected)
            ages = np.arange(len(candidates) - 1, -1, -1)
            weights = np.exp(-self.config.temporal_ensemble_coeff * ages)
            selected = np.average(np.stack(candidates), axis=0, weights=weights)
        selected = np.array(selected, dtype=np.float32, copy=True)
        if self._vla_gripper_action_indices:
            selected[list(self._vla_gripper_action_indices)] = self._action_vla_normalized[
                0, action_index, list(self._vla_gripper_action_indices)
            ]
        if self.task == 1:
            selected, self._vla_translation_latched = _select_latched_vla_translation(
                selected,
                self._action_vla_normalized[0, action_index],
                self._action_vla[0, action_index],
                self._vla_translation_latched,
                self.gripper_hysteresis,
            )
        else:
            self._vla_translation_latched = (False, False)
        selected_normalized = self._public(selected)
        robot_selected = np.asarray(self.policy.unnormalize_actions(selected_normalized), dtype=np.float32)
        expected_robot = (self.policy.config.robot_action_dim,)
        if robot_selected.shape != expected_robot or not np.isfinite(robot_selected).all():
            raise ValueError(f"selected robot action must be finite with shape {expected_robot}")
        robot_selected = np.array(robot_selected, copy=True)
        if self.task == 1:
            robot_selected = _apply_task1_motion_gain(
                robot_selected,
                latched=self._vla_translation_latched,
                config=self.task1_motion_gain,
            )
        if self._vla_gripper_action_indices:
            robot_selected[list(self._vla_gripper_action_indices)] = self._action_vla[
                0, action_index, list(self._vla_gripper_action_indices)
            ]
        diagnostics = FRSDiagnostics(
            float(change[0]),
            delta,
            max_abs,
            gate_weight=gate_weight,
            bypassed=low_gate_bypassed,
            clamped=residual_clamped,
        )
        result = FRSSteerResult(
            chunk_id=chunk_id,
            request_id=request_id,
            action_index=action_index,
            action_vla_normalized=self._public(self._action_vla_normalized),
            x_base=self._public(self._x_base),
            decoded_normalized=self._public(decoded_array),
            selected_normalized=selected_normalized,
            selected_action=self._public(robot_selected),
            tactile_sequence_length=self.history.window,
            diagnostics=diagnostics,
            encode_started_at=encode_started,
            encode_finished_at=encode_finished,
            decode_started_at=decode_started,
            decode_finished_at=decode_finished,
            tactile_refresh=refresh_mode,
            tactile_index=self._visible_tactile_index,
            tactile_refreshed=refreshed,
            state_index=action_index,
            monotonic_time=time.monotonic(),
            missing_action_indices=tuple(range(0 if self._last_action_index is None else self._last_action_index + 1, action_index)),
        )
        self._request_results[request_id] = (chunk_id, action_index, tactile_hash, result)
        self._last_action_index = action_index
        self.last_diagnostics = diagnostics
        self.last_vla_normalized = self._readonly(self._action_vla_normalized)
        self.last_frs_normalized = self._readonly(decoded_array)
        self.last_gate_probability = gate_weight
        self.last_bounded_residual = (
            None
            if learned_residual_array is None
            else self._readonly(learned_residual_array)
        )
        return result
