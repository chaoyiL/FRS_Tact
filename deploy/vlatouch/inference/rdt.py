"""Original RDT-1B backbone with an explicit FRS state/action adapter.

The pretrained 128D diffusion transformer and SigLIP/T5 encoders are retained.
FRS 7D states and 10D delta actions occupy explicitly stored unified slots;
normalization and fine-tuning are required before using the base as a prior.
"""

from __future__ import annotations

import importlib
import copy
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .common import CAMERAS, file_digest
from .common import rgb

RDT_FORMAT = "frs-rdt-base-v1"
# Preserve 7D pose6/gripper observations without guessing Euler vs axis-angle.
# Slots 36..38 are unused state dimensions; the output uses the complete rotation6d.
STATE_INDICES = [30, 31, 32, 33, 34, 35, 10]
ACTION_INDICES = [30, 31, 32, 33, 34, 35, 36, 37, 38, 10]


def rdt_slots(profile):
    if profile == "single-right-arm-7x10":
        return STATE_INDICES.copy(), ACTION_INDICES.copy()
    if profile == "dual-arm-20x20":
        # Raw state: left pose6/gripper, right pose6/gripper, left-relative-right pose6.
        # Preserve the relative pose in reserved state-only slots, without inventing a rotation conversion.
        return ([80, 81, 82, 83, 84, 85, 60] + STATE_INDICES + list(range(103, 109)),
                list(range(80, 89)) + [60] + ACTION_INDICES)
    raise ValueError(f"Unsupported RDT profile: {profile}")


def runner_class(source_root):
    root = Path(source_root).resolve()
    bundled = Path(__file__).resolve().parents[1] / "vendor/rdt"
    if root == bundled.resolve():
        from ..vendor.rdt.models.rdt_runner import RDTRunner
        return RDTRunner
    if not (root / "models/rdt_runner.py").is_file():
        raise FileNotFoundError(f"RDT source missing: {root}; set runtime_paths.rdt_source_root")
    existing = sys.modules.get("models")
    if existing:
        locations = list(getattr(existing, "__path__", []))
        if not locations or not all(Path(p).is_relative_to(root) for p in locations):
            raise ImportError("Another package named models is loaded; run RDT in a clean process")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module("models.rdt_runner").RDTRunner


def unified(value, indices, width=128):
    if value.shape[-1] != len(indices) or len(set(indices)) != len(indices) or max(indices) >= width:
        raise ValueError("Invalid RDT unified-vector mapping")
    result = value.new_zeros((*value.shape[:-1], width))
    result[..., indices] = value
    return result


def load_text_embeddings(path, expected_dim=4096):
    """Read exact-prompt T5 token sequences from an NPZ bank without pickle."""
    with np.load(path, allow_pickle=False) as archive:
        instructions = np.asarray(archive["instructions"])
        embeddings = np.asarray(archive["embeddings"], dtype=np.float32)
        if instructions.ndim != 1 or instructions.dtype.kind not in ("U", "S"):
            raise ValueError("Text embeddings require a one-dimensional string instructions array")
        if (embeddings.ndim != 3 or embeddings.shape[0] != len(instructions)
                or embeddings.shape[2] != expected_dim or not np.isfinite(embeddings).all()):
            raise ValueError(f"Text embeddings must be finite [N,L,{expected_dim}] tokens")
        mask = np.asarray(archive["attention_mask"]) if "attention_mask" in archive else np.ones(embeddings.shape[:2])
        if mask.shape != embeddings.shape[:2] or not np.isin(mask, [0, 1]).all():
            raise ValueError("Text embedding attention_mask must have shape [N,L] with 0/1 values")
        result = {}
        for instruction, tokens, valid in zip(instructions.astype(str), embeddings, mask.astype(bool), strict=True):
            if not instruction.strip() or instruction in result or not valid.any():
                raise ValueError("Text embedding prompts must be unique, nonempty, and contain valid tokens")
            result[instruction] = tokens[valid].copy()
        if not result:
            raise ValueError("Text embedding bank is empty")
        return result


class RDTEncoders:
    def __init__(self, config, device="cuda", dtype=torch.bfloat16):
        from transformers import SiglipImageProcessor, SiglipVisionModel

        self.config = copy.deepcopy(config)
        self.device, self.dtype = device, dtype
        self.local_files_only = bool(config.get("local_files_only", True))
        self.processor = SiglipImageProcessor.from_pretrained(
            config["vision_model"], local_files_only=self.local_files_only)
        self.vision = (
            SiglipVisionModel.from_pretrained(config["vision_model"], local_files_only=self.local_files_only)
            .to(device, dtype)
            .eval()
            .requires_grad_(False)
        )
        self.tokenizer, self.text = None, None
        self.text_bank = load_text_embeddings(config["text_embeddings"]) if config.get("text_embeddings") else {}
        self.max_length = int(config.get("max_language_tokens", 1024))
        self.camera_slots = config.get("camera_slots", [CAMERAS[0], CAMERAS[1], None])
        if len(self.camera_slots) != 3 or any(k is not None and k not in CAMERAS for k in self.camera_slots):
            raise ValueError("RDT camera_slots must describe front/right/left using camera0/camera1/null")
        self.text_cache = OrderedDict()
        if any(len(tokens) > self.max_length for tokens in self.text_bank.values()):
            raise ValueError("Precomputed text exceeds the trained max_language_tokens")
        if not self.text_bank:
            self._load_text_encoder()

    def _load_text_encoder(self):
        from transformers import AutoTokenizer, T5EncoderModel

        model = self.config.get("text_model")
        if not model or self.local_files_only and not Path(model).is_dir() and str(model).startswith("/"):
            raise FileNotFoundError(
                "T5 encoder is missing or the instruction is absent from the text embedding bank; "
                "set runtime_paths.text_model or precompute every exact instruction")
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=self.local_files_only)
        folder = Path(model)
        if ((folder / "pytorch_model.bin").is_file()
                and not (folder / "model.safetensors").is_file()
                and not (folder / "model.safetensors.index.json").is_file()):
            # The full XXL .bin can exceed Linux's writable-mapping allowance.
            # Read only encoder tensors into independent inference-precision storage.
            from .text_encoder import load_t5_encoder_bin
            text = load_t5_encoder_bin(folder, dtype=self.dtype)
        else:
            text = T5EncoderModel.from_pretrained(model, dtype=self.dtype,
                local_files_only=self.local_files_only)
        self.text = text.to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def language(self, instructions):
        for instruction in dict.fromkeys(instructions):
            if instruction not in self.text_cache:
                if instruction in self.text_bank:
                    tokens = torch.from_numpy(self.text_bank[instruction])
                else:
                    if self.text is None:
                        self._load_text_encoder()
                    inputs = self.tokenizer(
                        instruction, return_tensors="pt", truncation=True, max_length=self.max_length
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    tokens = self.text(**inputs).last_hidden_state[0].cpu()
                self.text_cache[instruction] = tokens
                if len(self.text_cache) > 128:
                    self.text_cache.popitem(last=False)
        tokens = [self.text_cache[x] for x in instructions]
        length = max(len(x) for x in tokens)
        batch = torch.zeros((len(tokens), length, tokens[0].shape[-1]), device=self.device, dtype=self.dtype)
        mask = torch.zeros((len(tokens), length), device=self.device, dtype=torch.bool)
        for i, token in enumerate(tokens):
            batch[i, : len(token)] = token.to(self.device)
            mask[i, : len(token)] = True
        return batch, mask

    @torch.no_grad()
    def images(self, histories):
        # Original RDT order: time-major [front, right wrist, left wrist].
        # FRS camera0 (black placeholder), camera1 (right wrist), missing left wrist.
        images = []
        for history in histories:
            for observation in history:
                blank = np.zeros_like(rgb(observation[CAMERAS[1]]))
                images.extend(Image.fromarray(blank if key is None else rgb(observation[key]))
                              for key in self.camera_slots)
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(
            self.device, self.dtype
        )
        tokens = self.vision(pixel_values=pixels).last_hidden_state
        return tokens.reshape(len(histories), -1, tokens.shape[-1])


class RDTBase:
    def __init__(self, config, *, runner=None, encoders=None):
        path = Path(config["checkpoint"])
        self.metadata = json.loads((path / "frs_adapter.json").read_text())
        if self.metadata.get("format") != RDT_FORMAT:
            raise ValueError("RDT must be fine-tuned/exported with train_vla_touch.train_rdt")
        self.profile = self.metadata.get("state_action_profile", "single-right-arm-7x10")
        self.state_indices, self.action_indices = rdt_slots(self.profile)
        if (self.metadata["state_indices"] != self.state_indices
            or self.metadata["action_indices"] != self.action_indices):
            raise ValueError("Unsupported RDT state/action slot mapping")
        self.state_mask_indices = self.metadata.get("state_mask_indices", self.action_indices)
        if self.state_mask_indices not in (self.state_indices, self.action_indices):
            raise ValueError("Unsupported RDT state mask")
        weights = path / self.metadata["weights_file"]
        if file_digest(weights) != self.metadata["weights_sha256"]:
            raise ValueError("RDT checkpoint checksum mismatch")
        self.device = config.get("device", "cuda")
        self.dtype = torch.bfloat16 if config.get("dtype", "bfloat16") == "bfloat16" else torch.float32
        self.runner = (
            runner
            if runner is not None
            else runner_class(config["source_root"]).from_pretrained(str(path), strict=True)
        )
        self.runner.to(self.device, self.dtype).eval().requires_grad_(False)
        self.runner.model.t_embedder.dtype = self.dtype
        self.runner.model.freq_embedder.dtype = self.dtype
        self.runner.num_inference_timesteps = int(config.get("num_steps", 5))
        self.encoder_config = copy.deepcopy(self.metadata["encoders"])
        self.encoder_config.update(config.get("encoder_overrides", {}))
        self.encoders = (
            encoders
            if encoders is not None
            else RDTEncoders(self.encoder_config, self.device, self.dtype)
        )
        self.seed = int(config.get("seed", 42))
        self.reset()

    def reset(self):
        self.previous, self.counter = None, 0

    @torch.inference_mode()
    def predict(self, observation, instruction):
        state = torch.as_tensor(observation["observation.state"], dtype=self.dtype, device=self.device)
        if state.shape != (len(self.state_indices),) or not torch.isfinite(state).all():
            raise ValueError(f"RDT input state must be finite with dimension {len(self.state_indices)}")
        stats = self.metadata["stats"]
        state = (state - state.new_tensor(stats["state"]["mean"])) / state.new_tensor(stats["state"]["std"])
        state = unified(state[None, None], self.state_indices)
        action_mask = torch.zeros((1, 1, 128), dtype=self.dtype, device=self.device)
        action_mask[..., self.action_indices] = 1
        state_mask = torch.zeros_like(action_mask)
        state_mask[..., self.state_mask_indices] = 1
        lang, lang_mask = self.encoders.language([instruction])
        previous = self.previous if self.previous is not None else observation
        visual = self.encoders.images([[previous, observation]])
        devices = (
            [torch.device(self.device).index or torch.cuda.current_device()]
            if str(self.device).startswith("cuda")
            else []
        )
        # Upstream sampler uses global torch RNG; isolate it from the tactile bridge.
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed + self.counter)
            language, images, state_traj = self.runner.adapt_conditions(
                lang, visual, torch.cat([state, state_mask], dim=-1))
            output = self.runner.conditional_sample(language, lang_mask, images, state_traj,
                action_mask, torch.tensor([self.metadata["fps"]], device=self.device))
        self.previous = {k: np.array(observation[k], copy=True) for k in CAMERAS}
        self.counter += 1
        action = output[0, :, self.action_indices].float()
        action = action * action.new_tensor(stats["action"]["std"]) + action.new_tensor(
            stats["action"]["mean"]
        )
        return action.cpu().numpy()
