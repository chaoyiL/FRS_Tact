"""Load a local T5 encoder without a writable mapping of its full checkpoint."""

from __future__ import annotations

import mmap
import sys
import warnings
import zipfile
from collections.abc import Mapping
from pathlib import Path

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers import T5Config, T5EncoderModel


def _check_archive(path):
    if not zipfile.is_zipfile(path):
        raise ValueError("T5 encoder loading requires a ZIP-format pytorch_model.bin")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        byteorders = [entry for entry in entries if entry.filename.endswith("/byteorder")]
        if len(byteorders) > 1 or any(entry.file_size > 8 for entry in byteorders):
            raise ValueError("Invalid checkpoint byteorder record")
        # PyTorch's legacy ZIP checkpoints without a byteorder entry default to little endian.
        byteorder = archive.read(byteorders[0]).decode("ascii") if byteorders else "little"
        if byteorder not in ("little", "big") or byteorder != sys.byteorder:
            raise ValueError(f"Checkpoint byteorder {byteorder!r} does not match host {sys.byteorder}")
        if any(entry.compress_type != zipfile.ZIP_STORED for entry in entries if "/data/" in entry.filename):
            raise ValueError("Compressed tensor records are unsupported by the read-only T5 loader")


def _tensor_location(name, tensor, file_size):
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or not tensor.is_floating_point():
        raise ValueError(f"Unsupported T5 weight tensor: {name}")
    offset = getattr(tensor.untyped_storage(), "_checkpoint_offset", None)
    if not isinstance(offset, int):
        raise RuntimeError(
            f"Missing _checkpoint_offset for {name}; this loader requires PyTorch FakeTensorMode ZIP offsets")
    shape, stride = tuple(tensor.shape), tuple(tensor.stride())
    if tensor.storage_offset() < 0 or any(value < 0 for value in stride):
        raise ValueError(f"Negative storage offsets/strides are unsupported: {name}")
    span = 0 if tensor.numel() == 0 else 1 + sum((size - 1) * step for size, step in zip(shape, stride, strict=True))
    offset += tensor.storage_offset() * tensor.element_size()
    if offset < 0 or offset + span * tensor.element_size() > file_size:
        raise ValueError(f"T5 weight shape/storage span exceeds checkpoint bounds: {name}")
    return offset, shape, stride, tensor.dtype, span


def _copy_tensor(mapping, location, dtype):
    offset, shape, stride, source_dtype, span = location
    if span == 0:
        return torch.empty(shape, dtype=dtype)
    # Torch warns about read-only buffers because its Tensor interface permits writes.
    # This view is only read; no mapped tensor leaves this function.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given buffer is not writable", category=UserWarning)
        raw = torch.frombuffer(mapping, dtype=source_dtype, count=span, offset=offset)
    view = None
    try:
        view = raw.as_strided(shape, stride)
        return view.to(dtype=dtype, copy=True)
    finally:
        del view, raw


def load_t5_encoder_bin(directory, *, dtype):
    """Return a CPU T5EncoderModel copied from an untouched local, unsharded bin.

    Only encoder/shared parameters are materialized. The source is opened read
    only and mapped MAP_PRIVATE | PROT_READ, never MAP_SHARED or writable COW.
    The returned model owns independent tensors and needs no additional disk cache.
    """
    directory = Path(directory).expanduser().resolve()
    path = directory / "pytorch_model.bin"
    if not path.is_file():
        raise FileNotFoundError(f"Local unsharded T5 checkpoint is missing: {path}")
    if (directory / "pytorch_model.bin.index.json").exists():
        raise ValueError("The read-only T5 loader supports an unsharded pytorch_model.bin only")
    if dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        raise ValueError("T5 encoder dtype must be a supported floating-point torch dtype")
    _check_archive(path)
    config = T5Config.from_pretrained(directory, local_files_only=True)
    with FakeTensorMode():
        metadata = torch.load(path, map_location="cpu", weights_only=True, mmap=False)
    if not isinstance(metadata, Mapping):
        raise ValueError("T5 checkpoint must contain a tensor state dictionary")
    selected = {name: value for name, value in metadata.items()
                if isinstance(name, str) and (name == "shared.weight" or name.startswith("encoder."))}
    if "shared.weight" not in selected or not any(name.startswith("encoder.block.") for name in selected):
        raise ValueError("Incomplete T5 checkpoint: missing shared or encoder weights")
    file_size = path.stat().st_size
    locations = {name: _tensor_location(name, value, file_size) for name, value in selected.items()}
    del selected, metadata
    state_dict, copied = {}, {}
    with path.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ) as mapping:
            for name, location in locations.items():
                # T5 shared.weight and encoder.embed_tokens.weight often reference one storage view.
                if location not in copied:
                    copied[location] = _copy_tensor(mapping, location, dtype)
                state_dict[name] = copied[location]
    model, info = T5EncoderModel.from_pretrained(
        None, config=config, state_dict=state_dict, dtype=dtype,
        local_files_only=True, output_loading_info=True)
    problems = {name: info.get(name) for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                if info.get(name)}
    if problems:
        raise ValueError(f"Incomplete or incompatible T5 encoder checkpoint: {problems}")
    return model.eval().requires_grad_(False)
