"""Optional upstream Octopi property-regression feedback (pretrained weights required)."""

from __future__ import annotations

import importlib
import sys
from collections import deque
from pathlib import Path

import torch
import yaml
from PIL import Image

from .inference.common import rgb


class OctopiProperties:
    def __init__(self, config, keys, device="cuda"):
        root = Path(config["source_root"]).resolve() / "octopi"
        if not (root / "octopi_s/utils/encoder.py").is_file():
            raise FileNotFoundError(f"Octopi source missing at {root}")
        exp = Path(config["checkpoint_dir"]).resolve()
        # The upstream loader warns and uses random weights when files are missing: forbid that.
        for name in (
            "run.yaml",
            "tactile_vificlip.pt",
            "dotted_tactile_adapter.pt",
            "plain_tactile_adapter.pt",
            "property_classifier.pt",
        ):
            if not (exp / name).is_file():
                raise FileNotFoundError(f"Required trained Octopi artifact: {exp / name}")
        sys.path.insert(0, str(root))
        try:
            encoder = importlib.import_module("octopi_s.utils.encoder")
            dataset = importlib.import_module("octopi_s.utils.dataset")
        except ImportError as error:
            raise RuntimeError(
                "Octopi requires its upstream environment (notably compatible transformers); see README"
            ) from error
        finally:
            sys.path.remove(str(root))
        cfg = yaml.safe_load((exp / "run.yaml").read_text())
        cfg["load_exp_path"] = str(exp)
        self.encoder, dotted, plain, self.regressor, loaded = encoder.load_encoder(cfg, device)
        kind = config.get("sensor_adapter", "plain")
        if kind not in ("plain", "dotted"):
            raise ValueError("sensor_adapter must be plain or dotted")
        self.adapter = plain if kind == "plain" else dotted
        for model in (self.encoder, self.adapter, self.regressor):
            model.eval().requires_grad_(False)
        self.transform = dataset.get_image_transforms(loaded["frame_size"], "physiclear", "test", 0.0)
        self.keys, self.device = tuple(keys), device
        self.frames = int(config.get("history_frames", 5))
        if self.frames < 2:
            raise ValueError("Octopi needs at least two tactile frames")
        self.reset()

    def reset(self):
        self.history = {k: deque(maxlen=self.frames) for k in self.keys}

    def observe(self, observation):
        for key in self.keys:
            self.history[key].append(self.transform(Image.fromarray(rgb(observation[key]))))

    @torch.inference_mode()
    def describe(self):
        descriptions = []
        for key, history in self.history.items():
            if len(history) < 2:
                descriptions.append(f"{key}: insufficient temporal history for Octopi properties")
                continue
            frames = torch.stack(list(history))[None].to(self.device)
            embedding, _, _, _ = self.encoder(frames, None, None)
            values = self.regressor(self.adapter(embedding))[0]
            if not torch.isfinite(values).all():
                raise RuntimeError("Octopi returned nonfinite properties")
            descriptions.append(
                f"{key}: Octopi property regression (hardness, roughness, ...)={values.cpu().tolist()}"
            )
        return "; ".join(descriptions)
