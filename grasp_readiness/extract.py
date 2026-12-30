"""在 π0.5 部署环境中批量提取冻结的就绪特征，无动作采样或设备连接。"""

import argparse
from pathlib import Path

import numpy as np

from . import CAMERA_KEYS


def extract(policy, task, images, states, batch_size):
    """逐批处理同帧左右腕和 20 维状态，末批补齐后去掉重复项以复用 JIT。"""
    if batch_size < 1 or not len(states) or len(states) != len(images):
        raise ValueError("批量必须为正且状态、双腕图像须逐帧对齐")
    results = []
    for i in range(0, len(states), batch_size):
        batch = [
            {"observation.state": state, **dict(zip(CAMERA_KEYS.values(), pair, strict=True))}
            for pair, state in zip(images[i:i + batch_size], states[i:i + batch_size], strict=True)
        ]
        padded = batch + [batch[-1]] * (batch_size - len(batch))
        results.append(policy.extract_readiness_batch(padded, task)[:len(batch)])
        if len(results) % 100 == 0 or i + batch_size >= len(states):
            print(f"已提取 {i + len(batch)}/{len(states)} 帧", flush=True)
    return np.concatenate(results)


def main():
    from deploy.pi05.deployment import make_policy_config
    from deploy.pi05.policy import Pi05RemotePolicy
    from .deploy import DEFAULT_CONFIG, load_readiness_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="共享 tacfrs.yaml")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    path = args.config.expanduser().resolve()
    config = load_readiness_config(path, mode="pi05")
    policy = Pi05RemotePolicy(make_policy_config(config, path, relative_to_config=True))
    task = config["observation"]["language_prompt"]
    with np.load(args.observations) as data:
        features = extract(policy, task, data["images"], data["states"], args.batch_size)
        metadata = {k: data[k] for k in ("sources", "episodes", "frames", "labels")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **metadata, features=features, checkpoint=str(policy.checkpoint), prompt=task)


if __name__ == "__main__":
    main()
