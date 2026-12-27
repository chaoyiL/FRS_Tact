"""SmolVLA 模型和数据集的归一化配置，供 FRS 生成动作缓存。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from lerobot.datasets import LeRobotDatasetMetadata

from .checkpoint import load_params, resolve_checkpoint
from .configuration import JaxSmolVLAConfig
from .data import canonicalize_dataset_stats, resolve_action_key
from .modeling import JaxSmolVLA
from .preprocessing import JaxSmolVLAPreprocessor


class SmolVLACacheSource:
    """加载冻结策略，并按指定来源归一化数据集的动作和状态。"""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        metadata: LeRobotDatasetMetadata,
        action_key: str | None,
        rename_map: Mapping[str, str] | None,
        normalization_source: str,
        local_files_only: bool,
    ):
        self.action_key = resolve_action_key(metadata.features, action_key)
        if normalization_source == "dataset":
            stats = canonicalize_dataset_stats(metadata.stats, self.action_key)
        elif normalization_source == "checkpoint":
            stats = None
        else:
            raise ValueError(
                "normalization_source must be 'checkpoint' or 'dataset', "
                f"got {normalization_source!r}"
            )

        path = resolve_checkpoint(checkpoint, local_files_only=local_files_only)
        self.config = JaxSmolVLAConfig.from_pretrained(path)
        self.params = load_params(path)
        self.model = JaxSmolVLA(self.config)
        self.preprocessor = JaxSmolVLAPreprocessor(
            path,
            self.config,
            rename_map=rename_map,
            stats=stats,
            local_files_only=local_files_only,
        )
