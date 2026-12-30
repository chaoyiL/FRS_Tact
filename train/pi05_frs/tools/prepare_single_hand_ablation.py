"""Freeze three matched insert experiments and a separate external-evaluation config."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import yaml

from train.pi05_frs.tools.train_frs import REPO_ROOT, load_config, validate_config
from train.pi05_frs.utils.ablation_analysis import METRIC_SCOPES

VARIANTS = {
    "full": {"composite_fm_target": "gated", "aux_decode_weight": 4.0},
    "no_decode": {"composite_fm_target": "gated", "aux_decode_weight": 0.0},
    "gt_endpoint": {"composite_fm_target": "gt", "aux_decode_weight": 4.0},
}
LOSS_PROFILES = ("original", "fm_decode")
DISABLED_AUXILIARIES = ("low_gate_safety_weight", "rank_weight", "repair_weight")


def build_configs(
    base: dict, *, output_root: Path, checkpoint: Path, norm_asset: str,
    train_root: Path, eval_root: Path, encoder: Path, epochs: int, seed: int,
    loss_profile: str = "original",
    supervision_ablation: str = "endpoint",
) -> dict[str, dict]:
    """Only the declared intervention differs between the three training runs."""
    if loss_profile not in LOSS_PROFILES:
        raise ValueError(f"Unknown loss profile: {loss_profile}")
    if supervision_ablation not in ("endpoint", "all_gt"):
        raise ValueError(f"Unknown supervision ablation: {supervision_ablation}")
    common = copy.deepcopy(base)
    common["checkpoint"] = str(checkpoint.resolve())
    common["allow_download"] = False
    common["datasets"] = [{
        "repo_id": "KaiyueChen/insert_02", "root": str(train_root.resolve()),
        "action_key": "action",
    }]
    common["norm_stats"].update(dir=str(checkpoint.resolve() / "assets"), asset_id=norm_asset)
    common["model"]["tactile_encoder_path"] = str(encoder.resolve())
    common["action_cache"].update(
        root=str(output_root / "cache" / "train_actions"),
        inference_seed=0, split_seed=42, val_fraction=0.1,
        max_episodes=None, max_samples=None,
    )
    common["tactile_embedding_cache"]["root"] = str(output_root / "cache" / "tactile")
    common["frs_training"].update(
        loss_mode="composite_gated", epochs=epochs, seed=seed,
        write_plots=True, save_training_raw=True, resume=False, resume_from=None,
    )
    if loss_profile == "fm_decode":
        common["frs_training"].update({key: 0.0 for key in DISABLED_AUXILIARIES})
    configs = {}
    for name, intervention in VARIANTS.items():
        config = copy.deepcopy(common)
        config["frs_training"].update(intervention, output=str(output_root / "runs" / name))
        if name == "gt_endpoint" and supervision_ablation == "all_gt":
            config["frs_training"].update(
                composite_decode_target="gt", **{key: 0.0 for key in DISABLED_AUXILIARIES}
            )
        validate_config(config, check_paths=False)
        config["action_cache"].pop("reverse_steps", None)
        configs[name] = config
    external = copy.deepcopy(configs["full"])
    external["datasets"] = [{
        "repo_id": "KaiyueChen/insert_01", "root": str(eval_root.resolve()),
        "action_key": "action",
    }]
    external["action_cache"].update(
        root=str(output_root / "cache" / "external_actions"), frame_stride=1,
    )
    # The evaluator reads BOTH cache splits. They never enter model selection.
    external["frs_training"]["output"] = str(output_root / "unused_external_training")
    validate_config(external, check_paths=False)
    configs["external"] = external
    return configs


def prepare(args: argparse.Namespace) -> Path:
    root = args.output_root.expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Experiment directory is not empty: {root}")
    configs = build_configs(
        load_config(args.base_config), output_root=root,
        checkpoint=args.vla_checkpoint.expanduser(), norm_asset=args.norm_asset,
        train_root=args.train_root.expanduser(), eval_root=args.eval_root.expanduser(),
        encoder=args.tactile_encoder.expanduser(), epochs=args.epochs, seed=args.seed,
        loss_profile=args.loss_profile,
        supervision_ablation=args.supervision_ablation,
    )
    config_root = root / "configs"
    config_root.mkdir(parents=True, exist_ok=False)
    for name, config in configs.items():
        (config_root / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    provenance = root / "provenance"
    provenance.mkdir()
    source_hashes = {}
    project = REPO_ROOT / "train/pi05_frs"
    source_files = list(project.glob("*.py"))
    for folder in ("tools", "utils", "pi05_cache", "src", "tests"):
        source_files.extend((project / folder).rglob("*.py"))
    for path in sorted(source_files):
        if any(part.startswith(".") for part in path.relative_to(REPO_ROOT).parts):
            continue
        relative = path.relative_to(REPO_ROOT)
        target = provenance / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        target.write_bytes(data)
        source_hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    (provenance / "source_sha256.json").write_text(json.dumps(source_hashes, indent=2))
    for command, filename in [
        (["git", "rev-parse", "HEAD"], "git_head.txt"),
        (["git", "diff", "--", "train/pi05_frs"], "working_tree.patch"),
    ]:
        result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        (provenance / filename).write_text(result.stdout)
    manifest = {
        "loss_profile": args.loss_profile,
        "supervision_ablation": args.supervision_ablation,
        "loss_weights": {
            name: {key: config["frs_training"].get(key, 0.0)
                   for key in ("aux_decode_weight", *DISABLED_AUXILIARIES)}
            for name, config in configs.items() if name in VARIANTS
        },
        "training_dataset": "KaiyueChen/insert_02",
        "external_dataset": "KaiyueChen/insert_01",
        "variants": {
            name: {key: config["frs_training"].get(key, "gated" if key == "composite_decode_target" else 0.0)
                   for key in ("composite_fm_target", "composite_decode_target", "aux_decode_weight",
                               *DISABLED_AUXILIARIES)}
            for name, config in configs.items() if name in VARIANTS
        },
        "gt_endpoint_semantics": (
            "FM and decode supervise all 10 GT dimensions; safety/rank/repair disabled; tactile inputs retained"
            if args.supervision_ablation == "all_gt"
            else "FM target is all 10 GT dimensions; all auxiliary losses unchanged"
        ),
        "primary_checkpoints": "best: selected only by insert_02 internal validation",
        "evaluation_snapshots": ["best"],
        "metric_scopes": dict(METRIC_SCOPES),
        "metric_prediction_source": "raw decoder output, including raw gripper for all10",
        "checkpoint_selection_metrics": "original arm9 criteria, unchanged by additional reports",
        "raw_predictions": "save both raw decoder and VLA-gripper-preserved actions",
        "training_config_sha256": {
            name: hashlib.sha256((config_root / f"{name}.yaml").read_bytes()).hexdigest()
            for name in configs
        },
    }
    (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=REPO_ROOT / "train/pi05_frs/configs/ablation_right.yaml")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--vla-checkpoint", type=Path, required=True)
    parser.add_argument("--norm-asset", required=True)
    parser.add_argument("--train-root", type=Path, required=True, help="Complete converted insert_02 v3 dataset")
    parser.add_argument("--eval-root", type=Path, required=True, help="Complete converted insert_01 v3 dataset")
    parser.add_argument("--tactile-encoder", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-profile", choices=LOSS_PROFILES, default="original",
                        help="fm_decode disables safety, rank and repair in all three runs")
    parser.add_argument("--supervision-ablation", choices=("endpoint", "all_gt"), default="endpoint",
                        help="all_gt also makes the third model's decode target GT and disables gate penalties")
    print(prepare(parser.parse_args()))


if __name__ == "__main__":
    main()
