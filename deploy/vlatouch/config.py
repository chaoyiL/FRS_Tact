"""Deployment configuration, preserving the checkpoint's training contract."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path

import yaml

PROFILES = {"single-right-arm-7x10": (7, 10), "dual-arm-20x20": (20, 20)}
SEMANTICS = "delta_xyz_rotation6d_columns_gripper_width_m"


def section(config, name):
    value = config.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"Missing mapping section: {name}")
    return value


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def positive_number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def load_config(path):
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")

    def resolve(value):
        p = Path(os.path.expandvars(str(value))).expanduser()
        return str((path.parent / p).resolve()) if not p.is_absolute() else str(p)

    config["checkpoint"] = resolve(config["checkpoint"])
    paths = config.setdefault("runtime_paths", {})
    for key in ("rdt_checkpoint", "rdt_source_root", "text_embeddings"):
        if paths.get(key):
            paths[key] = resolve(paths[key])
    for key in ("dinov2_model", "siglip_model", "text_model"):
        value = paths.get(key)
        if value and (paths.get("local_files_only", True) or str(value).startswith(("/", ".", "~"))):
            paths[key] = resolve(value)
    paths.setdefault("rdt_checkpoint", str(Path(config["checkpoint"]).parent.parent / "rdt" / "best"))
    paths.setdefault("rdt_source_root", str(Path(__file__).parent / "vendor" / "rdt"))
    for key in ("source_root", "checkpoint_dir"):
        if config.get("octopi", {}).get(key):
            config["octopi"][key] = resolve(config["octopi"][key])
    if config.get("runtime", {}).get("observe_output"):
        config["runtime"]["observe_output"] = resolve(config["runtime"]["observe_output"])
    config["_config_path"] = str(path)
    return config


def validate_config(config, contract):
    if contract.get("format") != "frs-vla-touch-v1" or contract.get("smoke_only"):
        raise ValueError("A trained frs-vla-touch-v1 controller is required")
    profile = contract.get("state_action_profile")
    if profile not in PROFILES or (contract.get("state_dim"), contract.get("action_dim")) != PROFILES[profile]:
        raise ValueError("Checkpoint state/action dimensions do not match its profile")
    if contract.get("action_semantics") != SEMANTICS:
        raise ValueError("Unsupported checkpoint action_semantics")
    if contract.get("base_policy", {}).get("type") != "rdt":
        raise ValueError("These deployment profiles require the trained RDT base policy")
    obs, ctrl = section(config, "observation"), section(config, "control")
    if obs.get("data_type") != "vitac" or obs.get("observation_profile") != "deco_vitac_224":
        raise ValueError("VLA-Touch requires the deco_vitac_224 camera/tactile observation profile")
    if obs.get("single_arm_mode", False) is not False or obs.get("no_state_obs_mode", False) is not False:
        raise ValueError("The server wire stays bimanual; the checkpoint determines client-side arm projection")
    if not isinstance(obs.get("language_prompt"), str) or not obs["language_prompt"].strip():
        raise ValueError("observation.language_prompt must be nonempty")
    if positive_int(ctrl.get("action_horizon"), "control.action_horizon") != contract["horizon"]:
        raise ValueError("Control horizon differs from the trained horizon")
    steps = positive_int(ctrl.get("steps_per_inference"), "control.steps_per_inference")
    if steps > contract["horizon"] or steps != contract["observation_stride"]:
        raise ValueError("RDT image-history cadence must match the trained observation_stride")
    hz = positive_number(ctrl.get("control_frequency"), "control.control_frequency")
    if not math.isclose(hz, contract["fps"], abs_tol=1e-6):
        raise ValueError("Control frequency differs from the trained fps")
    if positive_number(ctrl.get("controller_frequency"), "control.controller_frequency") < hz:
        raise ValueError("Controller frequency cannot be lower than control frequency")
    connection = section(config, "connection")
    if not str(connection.get("address", "")).strip():
        raise ValueError("connection.address is required")
    if positive_int(connection.get("port"), "connection.port") > 65535:
        raise ValueError("connection.port must be at most 65535")
    runtime = section(config, "runtime")
    limit = runtime.get("max_iterations", 0)
    if type(limit) is not int or limit < 0:
        raise ValueError("runtime.max_iterations must be a nonnegative integer")
    for mapping, key in ((runtime, "auto_start"), (config.get("planner", {}), "enabled"),
                         (config.get("octopi", {}), "enabled")):
        if key in mapping and type(mapping[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    positive_int(config.get("diffusion_steps", 10), "diffusion_steps")
    seed = config.get("seed", 42)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not str(config.get("device", "cuda:0")).strip():
        raise ValueError("device must be nonempty")


def resolve_token(connection):
    name = str(connection.get("token_env", "VB_ROBOT_TOKEN"))
    token = os.environ.get(name, "").strip()
    if connection.get("require_token", True) and not token:
        raise ValueError(f"Set {name} to a token accepted by the robot server")
    return token or None


def make_server_config(config):
    obs, ctrl = section(config, "observation"), section(config, "control")
    return {
        "task": 0, "data_type": "vitac", "observation_profile": "deco_vitac_224",
        "language_prompt": obs["language_prompt"], "single_arm_mode": False,
        "no_state_obs_mode": False, "control_frequency": float(ctrl["control_frequency"]),
        "controller_frequency": float(ctrl["controller_frequency"]),
        "steps_per_inference": int(ctrl["steps_per_inference"]),
        "action_horizon": int(ctrl["action_horizon"]),
    }


def missing_assets(config, contract=None):
    """List missing local prerequisites without downloading or loading a model."""
    paths = config.get("runtime_paths", {})
    problems = []
    for key in ("rdt_checkpoint", "dinov2_model", "siglip_model", "text_model"):
        if key == "text_model" and paths.get("text_embeddings") and not paths.get("text_model"):
            continue
        value = paths.get(key)
        if not value:
            problems.append(f"runtime_paths.{key} is not configured")
            continue
        if key != "rdt_checkpoint" and paths.get("local_files_only", True) is False and not str(value).startswith("/"):
            continue
        folder = Path(value)
        if not (folder / "config.json").is_file():
            problems.append(f"{key}: missing {folder / 'config.json'}")
        if not any(folder.glob("*.safetensors")) and not any(folder.glob("pytorch_model*.bin")):
            problems.append(f"{key}: no model weights in {folder}")
        for index in folder.glob("*.index.json"):
            shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
            for shard in sorted(shards):
                if not (folder / shard).is_file():
                    problems.append(f"{key}: missing shard {folder / shard}")
    if paths.get("rdt_checkpoint"):
        adapter = Path(paths["rdt_checkpoint"]) / "frs_adapter.json"
        if not adapter.is_file():
            problems.append(f"rdt_checkpoint: missing {adapter}")
        else:
            try:
                raw = adapter.read_bytes()
                metadata = json.loads(raw)
                if metadata.get("format") != "frs-rdt-base-v1":
                    problems.append("rdt_checkpoint: invalid frs_adapter.json format")
                expected = (contract or {}).get("base_adapter_sha256")
                if expected and hashlib.sha256(raw).hexdigest() != expected:
                    problems.append("rdt_checkpoint: adapter checksum differs from controller training contract")
                filename = metadata.get("weights_file")
                if not filename or not (adapter.parent / filename).is_file():
                    problems.append("rdt_checkpoint: missing weights_file declared in frs_adapter.json")
            except (ValueError, TypeError, AttributeError):
                problems.append(f"rdt_checkpoint: invalid JSON in {adapter}")
    for key in ("dinov2_model", "siglip_model"):
        folder = Path(paths.get(key, ""))
        if paths.get("local_files_only", True) and not (folder / "preprocessor_config.json").is_file():
            problems.append(f"{key}: missing image preprocessor config")
    if paths.get("text_model") and paths.get("local_files_only", True):
        folder = Path(paths["text_model"])
        if not (folder / "spiece.model").is_file() and not (folder / "tokenizer.json").is_file():
            problems.append(f"text_model: missing tokenizer in {folder}")
    if paths.get("text_embeddings") and not Path(paths["text_embeddings"]).is_file():
        problems.append(f"text_embeddings: missing {paths['text_embeddings']}")
    source = Path(paths.get("rdt_source_root", str(Path(__file__).parent / "vendor" / "rdt")))
    if not (source / "models" / "rdt_runner.py").is_file():
        problems.append(f"rdt_source_root: missing models/rdt_runner.py in {source}")
    if config.get("octopi", {}).get("enabled"):
        for key in ("source_root", "checkpoint_dir"):
            value = config["octopi"].get(key)
            if not value or not Path(value).is_dir():
                problems.append(f"octopi.{key}: missing directory")
    return problems


def missing_dependencies():
    modules = ("torch", "torchvision", "transformers", "diffusers", "timm", "sentencepiece",
               "cv2", "PIL", "requests", "websockets", "msgpack", "safetensors", "einops")
    return [name for name in modules if importlib.util.find_spec(name) is None]
