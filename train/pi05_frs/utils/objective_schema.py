"""FRS 训练目标的配置约束与元数据。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from utils.tacfrs import TRSpec


def endpoint_weight(spec: TRSpec, training: Mapping[str, Any]) -> float:
    """残差版默认使用单位端点权重，Gate 对照组沿用原系数。"""
    return training.get("aux_decode_weight", 1.0 if spec.predicts_delta else 4.0)


def time_alignment(spec: TRSpec | None, training: Mapping[str, Any]) -> bool:
    """对齐时以 t+k 的观测监督第 k 行。关闭对齐时仅以块首观测监督整块。"""
    aligned = training.get("time_alignment", True)
    if type(aligned) is not bool:
        raise ValueError("frs_training.time_alignment 必须为布尔值")
    if not aligned:
        if spec is None or not spec.predicts_delta or spec.tr_variant != "full":
            raise ValueError("time_alignment=false 仅适用于 TR-07-residual 的 full 变体")
        if endpoint_weight(spec, training) == 0:
            raise ValueError("time_alignment=false 不可与 aux_decode_weight=0 叠加")
    return aligned
