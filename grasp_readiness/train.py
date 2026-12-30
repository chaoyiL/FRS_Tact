"""在已冻结的 π0.5 双腕特征上，用所有已标注帧拟合两个独立的就绪输出头。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import CAMERA_KEYS
from .model import FEATURE_DIM, FORMAT, ReadinessHead


def sample_weights(labels: np.ndarray, sources: np.ndarray) -> torch.Tensor:
    """按来源和类别分配总权重。人工标签直接描述放行时机，每类权重取弱标签的两倍。"""
    weights = torch.zeros(len(labels))
    for source in np.unique(sources):
        for label in (0, 1):
            mask = (sources == source) & (labels == label)
            if mask.any():
                weights[mask] = (2. if source == "capture" else 1.) / mask.sum()
    return weights / weights.sum()


def fit_head(features, labels, sources, *, l2=.001):
    """单侧加权逻辑回归，特征统计量和优化过程均只使用本折的训练行。"""
    x = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.float32)
    if x.shape != (len(y), FEATURE_DIM) or not torch.isfinite(x).all():
        raise ValueError(f"需要与标签对齐且有限的 {FEATURE_DIM} 维输入")
    if y.ndim != 1 or not ((y == 0) | (y == 1)).all() or not 0 < y.sum() < len(y):
        raise ValueError("单侧训练必须同时包含正负样本，标签仅可取 0 或 1")
    if np.shape(sources) != tuple(y.shape):
        raise ValueError("每帧都需要标注来源")
    weights = sample_weights(np.asarray(labels), np.asarray(sources))
    model = ReadinessHead()
    model.fit_normalization(x, weights)
    normalized = model.normalize(x)
    torch.nn.init.zeros_(model.output.weight)
    torch.nn.init.zeros_(model.output.bias)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def objective():
        logits = model.output(normalized).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y, weight=weights, reduction="sum")
        return loss + .5 * l2 * model.output.weight.square().sum()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        if not torch.isfinite(loss):
            raise ValueError("就绪分类损失出现非有限值")
        loss.backward()
        return loss

    optimizer.step(closure)
    return model.eval(), objective().item()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--l2", type=float, default=.001, help="分类头的 L2 正则化强度")
    parser.add_argument("--threshold", type=float, default=.8)
    args = parser.parse_args(argv)
    if not 0 < args.l2 < np.inf or not 0 < args.threshold < 1:
        parser.error("L2 正则化强度必须是有限正数，阈值须在 (0, 1) 内")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(args.features) as data:
        features, labels = data["features"], data["labels"]
        sources, episodes = data["sources"], data["episodes"]
        backbone = dict(checkpoint=str(data["checkpoint"]), prompt=str(data["prompt"]))
    if (labels.shape != (len(features), 2) or features.shape != (len(labels), 2, FEATURE_DIM)
            or not np.isin(labels, (-1, 0, 1)).all()):
        raise ValueError("特征和标签必须是对齐的双腕数据，未标注侧使用 -1")
    params = dict(l2=args.l2)
    report = dict(**backbone, training=params, threshold=args.threshold, observations=len(labels), sides={})
    weights = {}
    for column, side in enumerate(CAMERA_KEYS):
        mask = labels[:, column] >= 0
        model, loss = fit_head(features[mask, column], labels[mask, column], sources[mask], **params)
        weights[side] = model.state_dict()
        counts = {}
        for source in np.unique(sources[mask]):
            which = mask & (sources == source)
            y = labels[which, column]
            counts[str(source)] = dict(episodes=len(np.unique(episodes[which])),
                                       positive=int(y.sum()), negative=int(len(y) - y.sum()))
        report["sides"][side] = dict(samples=int(mask.sum()), counts=counts, train_loss=loss)
        print(f"{side} 训练 {mask.sum()} 帧，加权损失 {loss:.5f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format=FORMAT, models=weights, threshold=args.threshold, **backbone), args.output / "best.pt")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"已保存 {args.output / 'best.pt'}")


if __name__ == "__main__":
    main()
