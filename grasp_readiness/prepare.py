"""将示教、现场记录与人工标注合并为逐帧双腕观测，未标注的一侧记为 -1。"""

import argparse
from pathlib import Path

import numpy as np

from . import CAMERA_KEYS
from .dataset import load_captures, load_samples


def combine(parts):
    """两侧同一观测只提取一次特征，每侧只训练明确标注的帧。"""
    rows = {}
    for source, side, samples in parts:
        column = tuple(CAMERA_KEYS).index(side)
        for i, (episode, frame, label) in enumerate(zip(
            samples.episodes, samples.frames, samples.labels, strict=True
        )):
            key = (source, str(episode), int(frame))
            if key not in rows:
                rows[key] = (samples.images[i], samples.states[i], [-1, -1])
            image, state, labels = rows[key]
            if labels[column] != -1 or label not in (0, 1):
                raise ValueError(f"重复或无效标签 {key} {side}")
            if not np.array_equal(state, samples.states[i]) or not np.array_equal(image, samples.images[i]):
                raise ValueError(f"左右侧引用了不同观测 {key}")
            labels[column] = int(label)
    rows = dict(sorted(rows.items()))
    sources, episodes, frames = zip(*rows)
    images, states, labels = zip(*rows.values())
    return dict(images=np.stack(images), states=np.stack(states), labels=np.asarray(labels, dtype=np.int8),
                sources=np.asarray(sources), episodes=np.asarray(episodes), frames=np.asarray(frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="LeRobot 数据集根目录")
    parser.add_argument("--field-manifest", type=Path, help="真机清单，仅混入 train 会话")
    parser.add_argument("--client-roots", type=Path, nargs="+", help="现场日志对应的客户端观测根目录")
    parser.add_argument("--captures", type=Path, help="人工采集目录")
    parser.add_argument("--observation-root", type=Path, help="仅含左腕图的人工标注对应的客户端日志根目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    demos = load_samples(args.data, sides=tuple(CAMERA_KEYS), image_size=224, seed=args.seed)
    parts = [("demo", side, samples) for side, samples in demos.items()]
    if args.field_manifest:
        from .field import field_samples, read_sessions

        sessions = read_sessions(args.field_manifest)
        for side in CAMERA_KEYS:
            samples = field_samples(sessions, side=side, image_size=224, client_roots=args.client_roots or ())
            if samples is not None:
                parts.append(("field", side, samples))
    if args.captures:
        samples = load_captures(args.captures, image_size=224, observation_root=args.observation_root)
        parts.append(("capture", "left", samples))
    data = combine(parts)
    print(f"双腕观测 {len(data['frames'])} 帧，左右标注数 {(data['labels'] >= 0).sum(0)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **data)


if __name__ == "__main__":
    main()
