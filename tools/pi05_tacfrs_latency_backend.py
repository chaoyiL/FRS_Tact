"""Local-checkpoint, saved-observation backend for Pi0.5 + TacFRS timing.

Importing this module and loading snapshots do not import a model stack. The
backend uses deployment policy/runtime methods directly and has no transport or
robot client. Its only outputs are in-memory predictions and stage timings.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import fields, is_dataclass
from functools import wraps
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np


_STEP = re.compile(r"step_(\d+)$")
StageCallback = Callable[[str, float], None]


def _image_key(stem: str) -> str | None:
    if stem.startswith("observation.images."):
        return stem
    if stem.startswith("observation_images_"):
        return "observation.images." + stem[len("observation_images_"):]
    return None


def load_observations(session_path: Path | str) -> list[dict[str, Any]]:
    """Read a session or single step in either deployment Saver naming scheme.

    JPEG/PNG images are decoded to HWC uint8 RGB; state and optional image NPY
    files are loaded without pickle. No model, checkpoint, or network is used.
    """
    import cv2

    root = Path(session_path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"saved observation session does not exist: {root}")
    root_match = _STEP.fullmatch(root.name)
    steps = [(int(root_match.group(1)), root)] if root_match is not None else []
    if root_match is None:
        for child in root.iterdir():
            match = _STEP.fullmatch(child.name)
            if child.is_dir() and match is not None:
                steps.append((int(match.group(1)), child))
    if not steps:
        raise ValueError(f"no saved step_ directories found in {root}")

    observations: list[dict[str, Any]] = []
    for _, directory in sorted(steps):
        state_files = [directory / name for name in ("observation.state.npy", "observation_state.npy")]
        state_path = next((path for path in state_files if path.is_file()), None)
        if state_path is None:
            raise ValueError(f"saved snapshot is missing observation state: {directory}")
        state = np.asarray(np.load(state_path, allow_pickle=False), dtype=np.float32)
        if state.ndim != 1 or not np.isfinite(state).all():
            raise ValueError(f"saved observation state must be a finite vector: {state_path}")
        observation: dict[str, Any] = {"observation.state": state}
        for path in sorted(directory.iterdir()):
            key = _image_key(path.stem)
            if not path.is_file() or key is None:
                continue
            if path.suffix.lower() == ".npy":
                rgb = np.asarray(np.load(path, allow_pickle=False))
            elif path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"cannot decode saved image: {path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                continue
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.size == 0:
                raise ValueError(f"saved image must be nonempty HWC RGB: {path}")
            if key in observation:
                raise ValueError(f"duplicate saved image for {key}: {directory}")
            observation[key] = np.ascontiguousarray(rgb)
        if len(observation) == 1:
            raise ValueError(f"saved snapshot has no observation images: {directory}")
        observations.append(observation)
    return observations


class _StageTimer:
    def __init__(self, callback: StageCallback | None, synchronize: Callable[[Any], Any]):
        self.callback = callback
        self.synchronize = synchronize

    def call(self, name: str, operation: Callable[[], Any]) -> Any:
        if self.callback is None:
            return operation()
        start = time.perf_counter_ns()
        value = operation()
        self.synchronize(value)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        self.callback(name, elapsed_ms)
        return value

    def wrap(self, name: str, operation: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(operation)
        def measured(*args: Any, **kwargs: Any) -> Any:
            if self.callback is not None:
                # Runtime preparation may have queued H2D input transfers.
                # Keep that wait in the enclosing full-revision clock rather
                # than charging an earlier transfer to this stage's compute.
                self.synchronize((args, kwargs))
            return self.call(name, lambda: operation(*args, **kwargs))

        return measured


def _select_device(jax_module: Any, *, require_gpu: bool) -> Any:
    backend = str(jax_module.default_backend())
    devices = tuple(jax_module.devices())
    if not devices:
        raise RuntimeError("JAX found no inference devices")
    if require_gpu and (backend not in {"gpu", "cuda", "rocm"} or devices[0].platform != "gpu"):
        raise RuntimeError(
            f"GPU inference was required, but JAX selected {backend}: {devices}. "
            "Use the deploy/pi05 environment with a working GPU, or explicitly allow CPU for diagnostics."
        )
    return devices[0]


def _require_reverse_flow(metadata: Mapping[str, Any]) -> None:
    extra = metadata.get("extra_metadata", {})
    decoder = metadata.get("decoder_config", {})
    if (
        extra.get("loss_mode") == "learned_residual_gated"
        or decoder.get("output_mode", "flow") != "flow"
    ):
        raise ValueError(
            "This checkpoint uses learned residual inference and bypasses reverse integration; "
            "the Pi0.5 + TacFRS reverse-flow benchmark requires a flow checkpoint."
        )


def _local_directory(value: Any, config_path: Path, name: str) -> Path:
    if not isinstance(value, str) or not value or "://" in value:
        raise ValueError(f"{name} must be a local directory, got {value!r}")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    # Keep the configured directory name used by the shared source manifest.
    path = Path(os.path.abspath(path))
    if not path.is_dir():
        raise FileNotFoundError(f"{name} directory does not exist: {path}")
    return path


def _tokenizer_path(checkpoint: Path) -> Path:
    override = os.environ.get("PI05_TOKENIZER_PATH")
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"PI05_TOKENIZER_PATH is not a local tokenizer file: {path}")
        return path
    cache = Path(os.environ.get("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser()
    candidates = (
        checkpoint / "paligemma_tokenizer.model",
        checkpoint / "assets" / "paligemma_tokenizer.model",
        cache / "big_vision" / "paligemma_tokenizer.model",
    )
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "No local paligemma_tokenizer.model found. Set PI05_TOKENIZER_PATH to an existing file; "
        "this offline benchmark never downloads tokenizer assets."
    )


def _make_offline_policy(config: Any, tokenizer_path: Path, timer: _StageTimer) -> Any:
    """Use the deployment policy with an instance-local, cache-only tokenizer.

    The deployment constructor hardcodes a downloading tokenizer constructor.
    This small subclass builds its same model/transforms from local files, then
    inherits the actual input, sampling, normalization, and action methods.
    """
    import jax
    import jax.numpy as jnp
    import sentencepiece
    from flax import nnx

    from deploy.pi05 import policy as policy_module
    from deploy.pi05.utils import pi05_source_model as source

    class LocalTokenizer(policy_module.PaligemmaTokenizer):
        def __init__(self, max_len: int):
            self._max_len = max_len
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))

    class OfflinePolicy(policy_module.Pi05RemotePolicy):
        def __init__(self):
            self.config = config
            image_keys = tuple(config.camera_map)
            model_config = policy_module.Pi0Config(
                pi05=True,
                action_dim=config.action_dim,
                action_horizon=config.action_horizon,
                paligemma_variant=config.paligemma_variant,
                action_expert_variant=config.action_expert_variant,
                image_keys=image_keys,
            )
            self.checkpoint = Path(config.checkpoint)
            self.model = policy_module.load_pi0(self.checkpoint, config=model_config)
            all_stats = policy_module.load_norm_stats(config.assets_dir, config.asset_id)
            missing = {"state", "actions"} - set(all_stats)
            if missing:
                raise ValueError(f"norm stats are missing keys: {sorted(missing)}")
            self.state_stats = policy_module._validate_stats(all_stats["state"], dim=config.state_dim, name="state")
            self.action_stats = policy_module._validate_stats(
                all_stats["actions"], dim=config.robot_action_dim, name="actions"
            )
            transforms = policy_module.transforms
            self._normalize_state = transforms.Normalize(
                {"state": self.state_stats}, use_quantiles=config.use_quantile_norm, strict=True
            )
            self._unnormalize_actions = transforms.Unnormalize(
                {"actions": self.action_stats}, use_quantiles=config.use_quantile_norm
            )
            self._input_transform = transforms.compose([
                policy_module.PickTubeInputs(model_type=model_config.model_type, image_keys=image_keys),
                transforms.Normalize({"state": self.state_stats}, use_quantiles=config.use_quantile_norm, strict=True),
                transforms.TokenizePrompt(LocalTokenizer(model_config.max_token_len),
                                          discrete_state_input=model_config.discrete_state_input),
                transforms.PadStatesAndActions(model_config.action_dim),
            ])
            self._sample_actions = policy_module.nnx_utils.module_jit(
                self.model.sample_actions, static_argnames=("num_steps",)
            )
            self._rng = None
            self._rng_seed = None

        def reverse_action_chunk(self, observation: Mapping[str, Any], task: str,
                                 actions: Any, *, num_steps: int, solver: str) -> Any:
            if timer.callback is None:
                return super().reverse_action_chunk(observation, task, actions,
                                                    num_steps=num_steps, solver=solver)
            if solver not in {"euler", "fireflow", "slerpflow"}:
                raise ValueError(f"unsupported reverse solver: {solver!r}")

            def prepare():
                prepared = self.prepare_observation(observation, task)
                model_actions = jnp.asarray(actions, dtype=jnp.float32)
                _, state = nnx.split(self.model)
                cache = source._jitted_prefix(self.model)(state, prepared)
                # Separate prefix encoding from the ODE clock. State is already
                # resident; waiting on cache also waits for its observation inputs.
                jax.block_until_ready((cache, model_actions))
                return state, cache, model_actions

            state, cache, model_actions = timer.call("reverse_preparation", prepare)
            return timer.call("reverse_integration", lambda: source._jitted_reverse(
                self.model, num_steps=num_steps, solver=solver
            )(state, cache, jnp.asarray(model_actions, dtype=jnp.float32)))

    return OfflinePolicy()


class _OfflineBackend:
    def __init__(self, runtime: Any, *, task: str, seed: int, sample_steps: int,
                 metadata: dict[str, Any], timer: _StageTimer, jax_module: Any,
                 device: Any = None):
        self.runtime = runtime
        self.policy = runtime.policy
        self.task = task
        self.seed = seed
        self.sample_steps = sample_steps
        self.metadata = metadata
        self._jax = jax_module
        self._device = device
        self._timer = timer
        # Assign wrappers only on these newly-created instances. Existing runtime
        # classes and deployment methods remain untouched.
        for target, method, stage in (
            (self.policy, "predict_action_chunk", "source_sampling"),
            (self.policy, "reverse_action_chunk", "reverse_total"),
            (self.runtime, "_encode_observation", "tactile_encode"),
            (self.runtime, "_infer_action_chunk", "revision_network"),
        ):
            setattr(target, method, timer.wrap(stage, getattr(target, method)))

    def _context(self):
        return self._jax.default_device(self._device) if self._device is not None else nullcontext()

    def prepare_observation(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        from deploy.pi05.deployment import prepare_observation
        from deploy.pi05.right_arm_adapter import project_right_observation

        observation = raw
        if self.policy.config.state_action_profile == "single-right-arm-7x10":
            state = np.asarray(raw.get("observation.state"))
            if state.shape == (20,):
                observation = project_right_observation(raw)
        keys = tuple(dict.fromkeys((*self.policy.robot_image_keys, *self.runtime.tactile_keys)))
        prepared = prepare_observation(observation, state_dim=self.policy.config.state_dim, image_keys=keys)
        for key in keys:
            image = prepared[key]
            if image.dtype != np.uint8 or image.shape != (224, 224, 3):
                raise ValueError(f"{key} must be a saved 224x224 HWC uint8 RGB image; got {image.shape}, {image.dtype}")
        return prepared

    def reset_episode(self, observation: Mapping[str, Any]) -> Any:
        with self._context():
            return self.runtime.reset_episode(observation)

    def begin_chunk(self, chunk_id: int, observation: Mapping[str, Any]) -> Any:
        with self._context():
            return self.runtime.begin_chunk(chunk_id, observation, self.task,
                                            seed=self.seed, num_steps=self.sample_steps)

    def revise(self, chunk_id: int, request_id: int, observation: Mapping[str, Any], action_index: int) -> Any:
        with self._context():
            return self.runtime.steer_action(chunk_id, request_id, observation, action_index)

    def end_chunk(self, chunk_id: int) -> Any:
        return self.runtime.end_chunk(chunk_id)

    def synchronize(self, value: Any) -> Any:
        if is_dataclass(value) and not isinstance(value, type):
            self._jax.block_until_ready(tuple(getattr(value, field.name) for field in fields(value)))
        else:
            self._jax.block_until_ready(value)
        # begin_chunk also queues the device copy kept privately for revisions.
        self._jax.block_until_ready(getattr(self.runtime, "_x_base_device", None))
        return value


def load_offline_config(payload: bytes) -> dict[str, Any]:
    """离线计时与部署使用同一配置解析入口。"""
    import yaml
    from deploy.pi05.deployment import prepare_deployment_config

    return prepare_deployment_config(yaml.safe_load(payload)["deploy"], "frs")


def create_backend(config_path: Path | str, stage_callback: StageCallback | None = None,
                   *, require_gpu: bool = True) -> _OfflineBackend:
    """Load only local Pi0.5/TacFRS/encoder weights; never construct a client."""
    from deploy.pi05.deployment import make_policy_config
    from deploy.pi05.frs_config import (
        parse_gripper_hysteresis_config,
        parse_task1_motion_gain_config,
        parse_task_switch,
    )

    path = Path(config_path).expanduser().resolve()
    payload = path.read_bytes()
    config = load_offline_config(payload)
    checkpoint = _local_directory(config["checkpoint"], path, "Pi0.5 checkpoint")
    assets = _local_directory(config["norm_stats"]["dir"], path, "normalization assets")
    frs_checkpoint = _local_directory(config["frs"]["checkpoint"], path, "TacFRS checkpoint")
    encoder_checkpoint = _local_directory(config["frs"]["tactile_encoder_checkpoint"], path, "tactile encoder checkpoint")
    if not (checkpoint / "params").is_dir():
        raise FileNotFoundError(f"Pi0.5 checkpoint is missing local params/: {checkpoint}")
    stats_file = assets / str(config["norm_stats"]["asset_id"]) / "norm_stats.json"
    if not stats_file.is_file():
        raise FileNotFoundError(f"local normalization statistics are missing: {stats_file}")
    checkpoint_metadata = json.loads((frs_checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    _require_reverse_flow(checkpoint_metadata)
    if config["frs"].get("hard_low_gate_bypass", False):
        raise ValueError("frs.hard_low_gate_bypass must be false to measure every TacFRS decode invocation")
    tokenizer = _tokenizer_path(checkpoint)
    # Environment flags cover libraries imported by the model; all paths used
    # below are additionally checked local before reaching their loaders.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import jax
    from deploy.pi05.frs_runtime import FRSRuntime
    from deploy.pi05.frs_spec import deployment_spec

    device = _select_device(jax, require_gpu=require_gpu)
    timer = _StageTimer(stage_callback, jax.block_until_ready)
    # Copy parsed config, never edit the deployment YAML or its caller's objects.
    config["checkpoint"] = str(checkpoint)
    config["norm_stats"]["dir"] = str(assets)
    config["frs"]["checkpoint"] = str(frs_checkpoint)
    config["frs"]["tactile_encoder_checkpoint"] = str(encoder_checkpoint)
    policy_config = make_policy_config(config, path, relative_to_config=True)
    sample_steps = int(config.get("num_steps", 10))
    with jax.default_device(device):
        policy = _make_offline_policy(policy_config, tokenizer, timer)
        runtime = FRSRuntime(
            config["frs"], spec=deployment_spec(config), config_path=path,
            policy=policy, source_sample_steps=sample_steps,
            gripper_hysteresis=parse_gripper_hysteresis_config(config),
            task=parse_task_switch(config), task1_motion_gain=parse_task1_motion_gain_config(config),
        )
    solver = runtime.config.decode_solver
    steps = runtime.config.decode_steps
    metadata = {
        "backend": "pi05_tacfrs_offline",
        "software_versions": {"jax": jax.__version__, "jaxlib": version("jaxlib"),
                              "flax": version("flax"), "numpy": np.__version__},
        "compute_environment": {name: os.environ[name] for name in (
            "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "JAX_PLATFORMS", "JAX_PLATFORM_NAME",
            "JAX_CUDA_VISIBLE_DEVICES", "JAX_DEFAULT_MATMUL_PRECISION", "JAX_ENABLE_X64",
            "JAX_COMPILATION_CACHE_DIR", "JAX_LOG_COMPILES", "XLA_FLAGS",
            "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "XLA_PYTHON_CLIENT_ALLOCATOR", "TF_GPU_THREAD_MODE", "TF_GPU_THREAD_COUNT",
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        ) if name in os.environ},
        "dtype": {"source_checkpoint_restore": "bfloat16", "model_space_actions": "float32"},
        "jax_backend": str(device.platform),
        "default_jax_backend": str(jax.default_backend()),
        "device": str(device),
        "device_kind": str(getattr(device, "device_kind", "unknown")),
        "devices": [str(value) for value in jax.devices()],
        "require_gpu": bool(require_gpu),
        "config_path": str(path),
        "config_sha256": hashlib.sha256(payload).hexdigest(),
        "checkpoint": str(checkpoint),
        "tacfrs_checkpoint": str(frs_checkpoint),
        "tactile_encoder_checkpoint": str(encoder_checkpoint),
        "tokenizer_path": str(tokenizer),
        "state_action_profile": policy_config.state_action_profile,
        "state_dim": policy_config.state_dim,
        "action_dim": policy_config.action_dim,
        "robot_action_dim": policy_config.robot_action_dim,
        "action_horizon": policy_config.action_horizon,
        "configured_control_hz": float(config["control"]["control_frequency"]),
        "sample_steps": sample_steps,
        "reverse_steps": runtime.config.reverse_steps,
        "reverse_solver": runtime.config.reverse_solver,
        "decode_steps": steps,
        "decode_solver": solver,
        "uses_reverse_integration": True,
        "shared_source_name": getattr(runtime, "shared_source_name", None),
        "active_wrists": list(getattr(runtime, "active_wrists", ())),
        "tactile_keys": list(runtime.tactile_keys),
        "tactile_window": runtime.history.window,
        "history_stride": runtime.config.history_stride,
        "revision_network_semantics": "full TacFRS decode solver, not a single velocity forward",
        "velocity_evaluations_per_revision": steps + 1 if solver == "fireflow" else steps,
        "source_sampling_semantics": "deployment predict_action_chunk, including observation preparation and source prefix encoding",
        "reverse_total_semantics": "deployment reverse_action_chunk, including observation preparation, prefix encoding, and reverse integration",
        "reverse_preparation_semantics": "observation preparation, model state split, and synchronized source prefix encoding",
        "reverse_integration_semantics": "existing _jitted_reverse solver invocation with a prepared prefix cache and synchronized output",
        "tactile_encode_semantics": "deployment _encode_observation, including image preprocessing and encoder device transfer",
        "stage_timing_enabled": stage_callback is not None,
        "offline_only": True,
    }
    return _OfflineBackend(runtime, task=str(config["observation"]["language_prompt"]),
                           seed=int(config.get("seed", 0)), sample_steps=sample_steps,
                           metadata=metadata, timer=timer, jax_module=jax, device=device)
