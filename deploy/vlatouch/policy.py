"""Checkpoint-compatible RDT prior followed by the learned tactile controller."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .inference.common import CAMERAS, FORMAT, digest, file_digest


def check_artifact(path):
    """Verify the original artifact, without loading Torch or changing its metadata."""
    path = Path(path).expanduser()
    sidecar = json.loads(path.with_suffix(".json").read_text())
    if sidecar.get("format") != FORMAT or file_digest(path) != sidecar.get("sha256"):
        raise ValueError("VLA-Touch artifact checksum/format mismatch")
    return sidecar


def resolve_runtime_paths(checkpoint, contract, overrides=None):
    """Resolve machine-specific files separately from the immutable training contract."""
    paths = dict(overrides or {})
    sibling = Path(checkpoint).expanduser().resolve().parent.parent / "rdt/best"
    fallback = sibling if (sibling / "frs_adapter.json").is_file() else contract["base_policy"]["checkpoint"]
    paths["rdt_checkpoint"] = str(Path(paths.get("rdt_checkpoint") or fallback).expanduser().resolve())
    bundled = Path(__file__).resolve().parent / "vendor/rdt"
    paths["rdt_source_root"] = str(Path(paths.get("rdt_source_root") or bundled).expanduser().resolve())
    paths["local_files_only"] = bool(paths.get("local_files_only", True))
    return paths


def predict_prior(base, observation, instruction, horizon, action_dim):
    clean = {key: value for key, value in observation.items()
             if key == "observation.state" or key in CAMERAS}
    actions = np.asarray(base.predict(clean, instruction), dtype=np.float32)
    if actions.ndim != 2 or actions.shape[0] < horizon or actions.shape[1] != action_dim:
        raise ValueError(f"Base must return physical actions [H>= {horizon},{action_dim}], got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("Nonfinite base actions")
    return actions[:horizon].copy()


class VLATouchPolicy:
    def __init__(self, checkpoint, *, device="cuda", base=None, vision=None,
                 planner=None, planner_config=None, octopi_config=None,
                 diffusion_steps=10, seed=42, runtime_paths=None):
        import torch

        from .inference.controller import TouchController
        from .inference.features import DINOFeatures, TactileFeatures

        sidecar = check_artifact(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if payload.get("format") != FORMAT:
            raise ValueError("Not an FRS VLA-Touch checkpoint")
        if digest(sidecar["contract"]) != digest(payload["contract"]):
            raise ValueError("Artifact sidecar/embedded contract mismatch")
        self.contract = copy.deepcopy(payload["contract"])
        self.runtime_paths = resolve_runtime_paths(checkpoint, self.contract, runtime_paths)
        adapter = Path(self.runtime_paths["rdt_checkpoint"]) / "frs_adapter.json"
        if "base_adapter_sha256" in self.contract:
            if not adapter.is_file():
                raise FileNotFoundError(f"Frozen RDT adapter missing: {adapter}; set runtime_paths.rdt_checkpoint")
            if file_digest(adapter) != self.contract["base_adapter_sha256"]:
                raise ValueError("Frozen RDT base changed since controller training (adapter checksum mismatch)")

        # Apply relocation only after checking original sidecar, payload and adapter identity.
        self.base_config = copy.deepcopy(self.contract["base_policy"])
        self.base_config.update(checkpoint=self.runtime_paths["rdt_checkpoint"],
                                source_root=self.runtime_paths["rdt_source_root"], device=str(device))
        encoders = {"local_files_only": self.runtime_paths["local_files_only"]}
        for key, target in (("siglip_model", "vision_model"), ("text_model", "text_model"),
                            ("text_embeddings", "text_embeddings")):
            if self.runtime_paths.get(key):
                encoders[target] = str(self.runtime_paths[key])
        self.base_config["encoder_overrides"] = encoders
        self.vision_config = copy.deepcopy(self.contract["vision"])
        self.vision_config["local_files_only"] = self.runtime_paths["local_files_only"]
        if self.runtime_paths.get("dinov2_model"):
            self.vision_config["model"] = str(self.runtime_paths["dinov2_model"])

        model_config = payload["model_config"]
        for key in ("state_dim", "action_dim", "horizon"):
            if model_config[key] != self.contract[key]:
                raise ValueError(f"Controller {key} disagrees with the training contract")
        self.model = TouchController(model_config, payload["stats"]).to(device)
        self.model.load_state_dict(payload["ema"], strict=True)
        self.model.eval().requires_grad_(False)
        # Keep metadata available without retaining a duplicate checkpoint tensor dictionary.
        self.artifact = {key: value for key, value in payload.items() if key != "ema"}
        del payload
        if base is None:
            if self.base_config["type"] != "rdt":
                raise ValueError("This deployment requires the trained FRS RDT base")
            from .inference.rdt import RDTBase
            base = RDTBase(self.base_config)
        self.base = base
        self.vision = vision if vision is not None else DINOFeatures(self.vision_config, device)
        self.tactile = TactileFeatures(self.contract["tactile_keys"], self.contract["tactile"])
        pc = planner_config or {}
        if planner is None and pc.get("enabled"):
            from .planner import DeepSeekPlanner
            planner = DeepSeekPlanner(pc)
        self.planner = planner
        self.planner_input_mode = pc.get("input_mode", getattr(planner, "config", {}).get("input_mode", "vision"))
        self.interval = int(pc.get("every_n_chunks", 8))
        self.scene_text = str(pc.get("scene_text", ""))
        if self.interval <= 0 or diffusion_steps <= 0:
            raise ValueError("Planner interval and diffusion steps must be positive")
        self.octopi = None
        if octopi_config and octopi_config.get("enabled"):
            from .octopi import OctopiProperties
            self.octopi = OctopiProperties(octopi_config, self.tactile.keys, device)
        self.device, self.steps, self.seed = str(device), int(diffusion_steps), int(seed)
        self.ready = False

    def _observation(self, observation):
        obs = dict(observation)
        state = np.asarray(obs["observation.state"], dtype=np.float32)
        if state.shape != (self.contract["state_dim"],) or not np.isfinite(state).all():
            raise ValueError(f"VLA-Touch requires finite {self.contract['state_dim']}D state")
        obs["observation.state"] = state
        if self.contract["black_camera0"]:
            obs[CAMERAS[0]] = np.zeros_like(obs[CAMERAS[0]])
        return obs

    def reset(self, observation, goal):
        import torch

        if not str(goal).strip():
            raise ValueError("A nonempty task goal is required")
        obs = self._observation(observation)
        self.tactile.reset(obs)
        self.base.reset()
        if self.planner:
            self.planner.reset()
        if self.octopi:
            self.octopi.reset()
        self.goal, self.instruction, self.iteration = str(goal), str(goal), 0
        self.generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self.done, self.ready = False, True

    def predict(self, observation):
        import torch

        if not self.ready:
            raise RuntimeError("Call reset(reference_observation, goal) before predict")
        if self.done:
            return None
        obs = self._observation(observation)
        tactile = self.tactile(obs)
        if self.octopi:
            self.octopi.observe(obs)
        if self.planner and self.iteration % self.interval == 0:
            feedback = self.tactile.describe(tactile)
            if self.octopi:
                feedback += "; " + self.octopi.describe()
            camera_keys = (CAMERAS[1],) if self.contract["black_camera0"] else CAMERAS
            scene_text = str(obs.get("scene_description", self.scene_text))
            if self.planner_input_mode == "vision":
                names = {CAMERAS[0]: "camera0 (left wrist)", CAMERAS[1]: "camera1 (right wrist)"}
                scene_text = (scene_text + "\nImage order: " + ", ".join(names[key] for key in camera_keys) + ".").strip()
            plan = self.planner.plan(self.goal, feedback,
                scene_text=scene_text, images=[obs[key] for key in camera_keys])
            self.done = plan.done
            if self.done:
                return None
            self.instruction = plan.instruction
        prior = predict_prior(self.base, obs, self.instruction,
                              self.contract["horizon"], self.contract["action_dim"])
        values = {"state": obs["observation.state"],
                  "vision": self.vision([obs[key] for key in CAMERAS]),
                  "tactile": tactile, "prior": prior}
        batch = {key: torch.as_tensor(value, dtype=torch.float32, device=self.device)[None]
                 for key, value in values.items()}
        refined = self.model.sample(batch, self.steps, self.generator)[0].cpu().numpy()
        if refined.shape != prior.shape or not np.isfinite(refined).all():
            raise RuntimeError("Invalid refined action chunk")
        self.iteration += 1
        return refined
