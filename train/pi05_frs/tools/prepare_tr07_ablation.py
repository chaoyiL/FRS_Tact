"""从仅监督实时行的 TR-07-residual Full 生成独立的训练消融配置。"""

import argparse
from pathlib import Path

import yaml

from train.pi05_frs.tools.train_frs import TRAIN_ROOT, load_config, validate_config
from train.pi05_frs.utils.objective_schema import endpoint_weight, time_alignment
from utils.tacfrs import TRSpec, TR_VARIANTS

T3_FULL = TRAIN_ROOT / "configs" / "t3_residual_full.yaml"
LOSS_ABLATIONS = {
    "loss_no_alignment": {"time_alignment": False},
    "loss_no_endpoint": {"aux_decode_weight": 0.0},
}


def prepare(full_config: Path, output_root: Path | None = None, *, include_variants: bool = False) -> list[Path]:
    """在输出根目录的 configs/ 下生成 YAML，沿用 Full 的数据和缓存，所有新组从头训练。"""
    full = load_config(full_config)
    validate_config(full, check_paths=False)
    full["action_cache"].pop("reverse_steps", None)  # 生成的配置继承统一 YAML。
    spec = TRSpec.from_config(full)
    hp = full["frs_training"]
    if not spec.predicts_delta or spec.tr_variant != "full":
        raise ValueError("消融对照必须是 TR-07-residual 的 full 变体")
    if not time_alignment(spec, hp) or endpoint_weight(spec, hp) <= 0:
        raise ValueError("消融对照要求 time_alignment=true、aux_decode_weight > 0")
    hp.pop("time_alignment", None)

    root = output_root or Path(hp["output"]).parent
    groups = dict(LOSS_ABLATIONS)
    if include_variants:
        groups.update({name: {} for name in sorted(TR_VARIANTS - {"full"})})
    configs = {}
    for name, changes in groups.items():
        path = root / "configs" / f"{name}.yaml"
        if path.exists():
            raise FileExistsError(f"消融配置已存在，保留原文件：{path}")
        training = dict(hp, output=str(root / name), resume=False, resume_from=None)
        training.update(changes)
        config = dict(full, tr_variant="full" if name in LOSS_ABLATIONS else name, frs_training=training)
        validate_config(config, check_paths=False)
        configs[path] = config

    (root / "configs").mkdir(parents=True, exist_ok=True)
    for path, config in configs.items():
        with path.open("x", encoding="utf-8") as file:
            yaml.safe_dump({"train": config}, file, sort_keys=False)
    return list(configs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-config", type=Path, default=T3_FULL, help="原 Full 训练 YAML，默认使用 T3 模板")
    parser.add_argument("--output-root", type=Path, help="各组的共同父目录，默认与 Full 输出同级")
    parser.add_argument("--include-variants", action="store_true", help="同时生成四个非默认 tr_variant")
    args = parser.parse_args()
    for path in prepare(args.full_config, args.output_root, include_variants=args.include_variants):
        print(path)


if __name__ == "__main__":
    main()
