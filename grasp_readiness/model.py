"""在冻结的 π0.5 特征上判断左右夹爪是否就绪。"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import CAMERA_KEYS

FORMAT = "grasp-readiness-pi05"
BLOCK_DIMS = (2048, 2048, 20)
FEATURE_DIM = sum(BLOCK_DIMS)


class ReadinessHead(nn.Module):
    """输入依次为同侧 SigLIP 局部特征、末尾融合 token 和归一化双臂状态。"""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(FEATURE_DIM))
        self.register_buffer("scale", torch.ones(FEATURE_DIM))
        self.output = nn.Linear(FEATURE_DIM, 1)

    @torch.no_grad()
    def fit_normalization(self, features: torch.Tensor, weights: torch.Tensor) -> None:
        """按训练样本权重对各块分别中心化，并缩放到相同的均方根范数。"""
        self.center.copy_(weights @ features)
        for block, scale in zip((features - self.center).split(BLOCK_DIMS, dim=1),
                                self.scale.split(BLOCK_DIMS), strict=True):
            rms = (weights @ block.square().sum(1)).sqrt()
            scale.fill_(rms.clamp_min(1e-6))

    def normalize(self, features: torch.Tensor) -> torch.Tensor:
        """使三块拼接后的加权均方根范数为 1。"""
        return (features - self.center) / self.scale / len(BLOCK_DIMS) ** .5

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.output(self.normalize(features)).squeeze(-1)


class Classifier:
    """加载左右独立的输出头，在 CPU 上用当前观测对应的一侧特征打分。"""

    def __init__(self, checkpoint: Path):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict) or saved.get("format") != FORMAT:
            raise ValueError(f"需要与 π0.5 特征匹配的分类头 {checkpoint}")
        self.threshold = float(saved["threshold"])
        if not 0 < self.threshold < 1:
            raise ValueError("就绪阈值必须在 (0, 1) 内")
        self.models = {}
        for side in CAMERA_KEYS:
            if side not in saved["models"]:
                raise ValueError(f"缺少 {side} 分类头 {checkpoint}")
            head = ReadinessHead()
            head.load_state_dict(saved["models"][side])
            self.models[side] = head.eval()

    @torch.inference_mode()
    def __call__(self, side: str, features: np.ndarray) -> float:
        if features.shape != (FEATURE_DIM,) or features.dtype != np.float32 or not np.isfinite(features).all():
            raise ValueError(f"{side} 分类头需要有限的 {FEATURE_DIM} 维 float32 特征")
        logit = self.models[side](torch.tensor(features))
        if not torch.isfinite(logit):
            raise ValueError(f"{side} 分类头输出非有限值")
        return logit.sigmoid().item()
