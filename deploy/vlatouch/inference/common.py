"""Small inference utilities, independent of training and model libraries."""

import hashlib
import json

import numpy as np

FORMAT = "frs-vla-touch-v1"
CAMERAS = ("observation.images.camera0", "observation.images.camera1")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def rgb(value, name="image"):
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{name}: expected HWC RGB, got {image.shape}")
    if image.dtype == np.uint8:
        return image
    if not np.issubdtype(image.dtype, np.floating) or not np.isfinite(image).all():
        raise ValueError(f"{name}: expected uint8 or finite float RGB")
    if image.min() < 0 or image.max() > 1:
        raise ValueError(f"{name}: float RGB must be in [0,1]")
    return np.rint(image * 255).astype(np.uint8)
