"""FRS 训练目标的配置约束与元数据。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from utils.tacfrs import TRSpec


def live_supervision(spec: TRSpec | None, training: Mapping[str, Any]) -> str:
    """实时反馈仍取自执行行 k，监督范围可选该行或整块。"""
    if "live_supervision" not in training:
        return "row"
    if spec is None:
        raise ValueError("live_supervision 仅适用于 TR-07-gate 和 TR-07-residual")
    mode = training["live_supervision"]
    if mode not in ("row", "all"):
        raise ValueError("frs_training.live_supervision 必须为 row 或 all")
    if mode == "all":
        if not spec.predicts_delta or spec.tr_variant != "full":
            raise ValueError("live_supervision=all 仅适用于 TR-07-residual 的 full 变体")
        if training.get("aux_decode_weight", 4.0) == 0:
            raise ValueError("live_supervision=all 不可与 aux_decode_weight=0 叠加")
    return mode
