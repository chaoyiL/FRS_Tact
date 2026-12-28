"""Frozen DINOv2 and causal tactile displacement features, shared with deployment."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from .common import rgb


class DINOFeatures:
    def __init__(self, config, device="cuda", model=None):
        self.device = torch.device(device)
        self.size = int(config.get("image_size", 224))
        if model is None:
            from transformers import Dinov2Model

            model = Dinov2Model.from_pretrained(
                config["model"], local_files_only=config.get("local_files_only", False)
            )
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.dim = int(model.config.hidden_size)
        if self.size <= 0 or self.size % int(model.config.patch_size):
            raise ValueError("DINO image_size must be a positive multiple of patch_size")

    @torch.inference_mode()
    def __call__(self, images):
        arrays = [cv2.resize(rgb(x), (self.size, self.size), interpolation=cv2.INTER_AREA) for x in images]
        x = torch.from_numpy(np.stack(arrays).transpose(0, 3, 1, 2).copy()).to(self.device).float() / 255
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        # Always normalize, including dark/black frames. Upstream's mean heuristic is intentionally removed.
        out = self.model(pixel_values=(x - mean) / std).last_hidden_state[:, 0]
        return out.float().cpu().numpy().reshape(-1)


class TactileFeatures:
    """Reference-to-current dense flow. These are pixel displacements, NOT Newtons.

    Unlike sequential flow this is independent of skipped frames and sampling rate.
    Calibrate at episode start / robot reset before contact, never on a future frame.
    """

    def __init__(self, keys, config):
        self.method = config.get("method")
        if self.method not in ("reference_flow", "gelsight_markers"):
            raise ValueError("Supported tactile methods: reference_flow, gelsight_markers")
        self.config = dict(config)
        self.keys, self.size = tuple(keys), int(config.get("image_size", 112))
        if self.size < 16:
            raise ValueError("tactile image_size must be >= 16")
        self.references = None
        self.dim = 3 * len(keys)

    def _gray(self, image):
        return cv2.cvtColor(cv2.resize(rgb(image), (self.size, self.size)), cv2.COLOR_RGB2GRAY)

    def reset(self, observation):
        self.references = [self._gray(observation[key]) for key in self.keys]
        for key, ref in zip(self.keys, self.references, strict=True):
            if ref.max() == 0:
                raise ValueError(f"{key} is a black placeholder; choose an active tactile sensor")
        if self.method == "gelsight_markers":
            import importlib.util
            from pathlib import Path

            source = (
                Path(self.config["source_root"]) / "VLA/residual_controller/tactile/marker/marker_tracker.py"
            )
            spec = importlib.util.spec_from_file_location("vla_touch_original_marker", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.trackers = [
                module.EnhancedMarkerTracker(
                    grid_rows=int(self.config.get("grid_rows", 7)),
                    grid_cols=int(self.config.get("grid_cols", 9)),
                    calibration_frame=cv2.cvtColor(rgb(observation[key]), cv2.COLOR_RGB2BGR),
                )
                for key in self.keys
            ]
            for key, tracker in zip(self.keys, self.trackers, strict=True):
                if tracker.baseline_markers is None or len(tracker.baseline_markers) < 4:
                    raise ValueError(f"{key}: insufficient GelSight markers for calibration")

    def __call__(self, observation):
        if self.references is None:
            raise RuntimeError("TactileFeatures.reset(reference_observation) is required")
        result = []
        for index, (key, ref) in enumerate(zip(self.keys, self.references, strict=True)):
            current = self._gray(observation[key])
            if current.max() == 0:
                raise ValueError(f"{key}: active sensor became a black placeholder")
            if self.method == "gelsight_markers":
                tracker = self.trackers[index]
                displacement = tracker.get_marker_state(
                    cv2.cvtColor(rgb(observation[key]), cv2.COLOR_RGB2BGR)
                )
                magnitude, direction = tracker.estimate_force(displacement)
                result.extend([magnitude, *direction])
                continue
            flow = cv2.calcOpticalFlowFarneback(ref, current, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            valid = ref > 10  # exclude the black sensor housing
            displacement = np.mean(flow[valid], axis=0)
            magnitude = float(np.linalg.norm(displacement))
            direction = displacement / max(magnitude, 1e-6)
            result.extend([magnitude, *direction])
        values = np.asarray(result, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite tactile displacement")
        return values

    def describe(self, features):
        parts = []
        for key, values in zip(self.keys, np.asarray(features).reshape(-1, 3), strict=True):
            parts.append(
                f"{key}: mean displacement magnitude={values[0]:.4f} pixels, direction=({values[1]:.3f},{values[2]:.3f})"
            )
        return (
            "; ".join(parts)
            + ". These are optical-flow proxies, not calibrated force or material-property measurements."
        )
