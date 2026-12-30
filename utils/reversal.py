"""所有模块从统一 YAML 读取动作反演步数，正向采样与解码独立。"""

from pathlib import Path
from typing import Final

import yaml


_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tacfrs.yaml"
REVERSE_STEPS: Final[int] = yaml.safe_load(_CONFIG.read_bytes())["train"]["action_cache"]["reverse_steps"]
if type(REVERSE_STEPS) is not int or REVERSE_STEPS != 15:
    raise ValueError("configs/tacfrs.yaml 的 train.action_cache.reverse_steps 必须为整数 15")


def require_reverse_steps(value: object) -> int:
    """拒绝与统一反演步数不一致的配置、调用参数或缓存。"""
    if type(value) is not int or value != REVERSE_STEPS:
        raise ValueError(f"reverse_steps 必须为 {REVERSE_STEPS}，收到 {value!r}。请使用 configs/tacfrs.yaml 的统一设置")
    return REVERSE_STEPS
