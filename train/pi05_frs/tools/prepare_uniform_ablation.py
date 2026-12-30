"""Prepare six fresh runs with one dimension and one policy for every loss."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import yaml

from train.pi05_frs.tools.train_frs import REPO_ROOT, load_config, validate_config
from train.pi05_frs.utils.objective_schema import composite_gated_objective_metadata

VARIANTS = ("full", "no_decode", "gt_endpoint")
MODES = {"arm9": 9, "all10": 10}


def build_uniform_configs(base: dict, *, root: Path, epochs: int = 20) -> dict[str, dict]:
    configs = {}
    for scope, dimensions in MODES.items():
        for name in VARIANTS:
            config = copy.deepcopy(base)
            training = config["frs_training"]
            for key in ("composite_fm_target", "composite_decode_target"):
                training.pop(key, None)
            training.update(
                output=str(root / scope / "runs" / name), loss_mode="composite_gated",
                loss_action_dim=dimensions,
                supervision_mode="gt" if name == "gt_endpoint" else "tactile_adaptive",
                epochs=epochs, resume=False, resume_from=None,
                aux_decode_weight=0. if name == "no_decode" else 4.,
                save_training_raw=True, write_plots=True,
            )
            if name == "gt_endpoint":
                training.update(low_gate_safety_weight=0., rank_weight=0., repair_weight=0.)
            validate_config(config, check_paths=False)
            config["action_cache"].pop("reverse_steps", None)
            configs[f"{scope}/{name}"] = config
    return configs


def prepare(source: Path, root: Path, *, epochs: int = 20) -> Path:
    source, root = source.resolve(strict=True), root.resolve()
    if root.exists():
        raise FileExistsError(f"Preserve existing experiments; choose a fresh output root: {root}")
    base = load_config(source / "configs/full.yaml")
    configs = build_uniform_configs(base, root=root, epochs=epochs)
    # Validate all assets before creating the experiment. Cache roots deliberately
    # continue to reference the exact existing, complete cache without rewriting it.
    for config in configs.values():
        validate_config(config, check_paths=True)
    root.mkdir(parents=True)
    hashes = {}
    for key, config in configs.items():
        scope, name = key.split("/")
        path = root / scope / "configs" / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance = root / "provenance"
    provenance.mkdir()
    source_hashes = {}
    project = REPO_ROOT / "train/pi05_frs"
    files = list(project.glob("*.py")) + [project / "pyproject.toml"]
    for folder in ("tools", "utils", "pi05_cache", "src", "tests"):
        files.extend((project / folder).rglob("*.py"))
    for path in sorted(files):
        relative = path.relative_to(REPO_ROOT)
        if any(part.startswith(".") for part in relative.parts):
            continue
        target = provenance / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        target.write_bytes(data)
        source_hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    (provenance / "source_sha256.json").write_text(json.dumps(source_hashes, indent=2))
    for command, name in ((["git", "rev-parse", "HEAD"], "git_head.txt"),
                          (["git", "diff", "--", "train/pi05_frs"], "working_tree.patch")):
        output = subprocess.run(command, cwd=REPO_ROOT, check=True, capture_output=True, text=True)
        (provenance / name).write_text(output.stdout)
    cache_manifest = Path(base["action_cache"]["root"]) / "KaiyueChen/insert_02/manifest.json"
    cache = json.loads(cache_manifest.read_text())
    if cache.get("status") != "complete":
        raise ValueError("training cache is incomplete")
    guards = [cache_manifest]
    tactile_metadata = Path(base["tactile_embedding_cache"]["root"]) / "KaiyueChen/insert_02/metadata.json"
    if tactile_metadata.exists():
        guards.append(tactile_metadata)
    manifest = {
        "repository": str(REPO_ROOT), "source_experiment": str(source), "epochs": epochs,
        "dataset": "KaiyueChen/insert_02", "training_samples": cache["train_sample_count"],
        "validation_samples": cache["val_sample_count"],
        "seed": base["frs_training"]["seed"], "batch_size": base["frs_training"]["batch_size"],
        "modes": MODES, "variants": list(VARIANTS), "evaluation_set": "train", "snapshot": "best",
        "checkpoint_selection": "same gate criteria as source, evaluated on each mode's loss dimensions",
        "cache_guard_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in guards},
        "config_sha256": hashes,
        "objectives": {key: {
            **composite_gated_objective_metadata(loss_action_dim=c["frs_training"]["loss_action_dim"],
                                                supervision_mode=c["frs_training"]["supervision_mode"]),
            "weights": {field: c["frs_training"][field] for field in
                        ("aux_decode_weight", "low_gate_safety_weight", "rank_weight", "repair_weight")},
        } for key, c in configs.items()},
    }
    (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (root / "README.md").write_text(f'''# Uniform 9D / 10D loss ablation

Six fresh runs on KaiyueChen/insert_02, {epochs} epochs each, batch {manifest['batch_size']}, seed {manifest['seed']}.
Training windows: {manifest['training_samples']}; internal validation windows: {manifest['validation_samples']}.
Frozen VLA, tactile encoder, normalization, cache records and split are identical to the source experiment.

| Variant | Every enabled loss uses | Decode weight | Safety / rank / repair |
|---|---|---:|---|
| full | tactile-adaptive supervision | 4 | 0.5 / 4 / 2 |
| no_decode | tactile-adaptive supervision | 0 | 0.5 / 4 / 2 |
| gt_endpoint | GT only | 4 | all disabled |

Each row is trained separately with `loss_action_dim=9` and `loss_action_dim=10`.
FM residuals, integrated endpoint losses, penalties, validation and primary reports all use that same dimension.
In arm9, the unused flow coordinate is fixed at zero at both training and decoding; no gripper supervision enters any loss.
In all10, the gripper is supervised by the same policy as every other coordinate and is not replaced in reported predictions.
GT-only losses are independent of gate values and VLA targets (the fixed cache x_base and tactile/state inputs are retained).

Best checkpoints use the original validation selection criteria, now computed on the matching dimensions.
Every run still completes all {epochs} epochs and retains its final checkpoint.
Final evaluation uses only the original TRAIN split, with full action horizon and per-episode gate-region means.
These are open-loop training-set results, not unseen-data performance or robot success rates.
Compare each mode with its own VLA baseline; 9D and 10D MSE have different denominators.

Results: `arm9/evaluation/train/best` and `all10/evaluation/train/best`.
Pipeline status: `runtime_status.json`; final verified comparison: `results_summary.json`.
Code is frozen under `provenance/source`; logs live in `logs`.
''')
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-experiment", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    print(prepare(args.source_experiment, args.output_root, epochs=args.epochs))


if __name__ == "__main__":
    main()
