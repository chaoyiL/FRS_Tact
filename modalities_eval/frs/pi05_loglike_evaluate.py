"""Pi0.5 FRS-only Gaussian-base likelihood from the original v2.1 parquet data.

Reconstructs and checks training record identity without requiring VLA predictions.
Scores the complete decoder action vector BEFORE deployment gripper replacement.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(directory):
    """Validate v3 bytes without unpickling a version-dependent optimizer tree."""
    metadata = json.loads((directory / "checkpoint.json").read_text())
    if metadata.get("version") != 3:
        raise ValueError("This Pi0.5 entrypoint requires checksummed checkpoint format v3")
    expected = {"params.npz", "checkpoint.json"}
    if metadata.get("has_opt_state"):
        expected.update(("opt_state.npz", "opt_state.treedef.pkl"))
    if set(metadata["files"]) != expected:
        raise ValueError("Incomplete checkpoint file manifest")
    for name, record in metadata["files"].items():
        if Path(name).name != name or record["generation"] != metadata["generation"]:
            raise ValueError("Invalid checkpoint file manifest")
        if name == "checkpoint.json":
            canonical = json.loads(json.dumps(metadata))
            canonical["files"][name]["sha256"] = ""
            payload = (json.dumps(canonical, sort_keys=True) + "\n").encode()
            size, digest = len(payload), hashlib.sha256(payload).hexdigest()
        else:
            path = directory / name
            size, digest = path.stat().st_size, file_sha256(path)
        if size != record["size"] or digest != record["sha256"]:
            raise ValueError(f"Checkpoint size/checksum mismatch: {name}")
    config, extra = metadata["decoder_config"], metadata["extra_metadata"]
    if config.get("output_mode", "flow") != "flow":
        raise ValueError("Residual-gate checkpoints are not flow likelihood models")
    if extra["loss_mode"] != "composite_gated" or config["decoder_input_version"] != 2:
        raise ValueError("Expected Pi0.5 composite_gated decoder input v2")
    from train_pi05_frs.utils.objective_schema import validate_composite_gated_objective_metadata

    validate_composite_gated_objective_metadata(extra)
    if config["num_tactile_tokens"] != 2 or config["state_dim"] != 7 or config["action_dim"] != 10:
        raise ValueError("Expected right-arm 7D state, 10D actions and two tactile streams")
    return metadata


def select_records(dataset_root, metadata, *, max_samples=100, episode_index=None):
    from utils.cache import SampleRecord, limit_records, records_digest, split_episodes

    episodes = [json.loads(line) for line in (dataset_root / "meta/episodes.jsonl").read_text().splitlines()]
    if [ep["episode_index"] for ep in episodes] != list(range(len(episodes))):
        raise ValueError("Expected contiguous, ordered episode metadata")
    sources = metadata["extra_metadata"]["cache_configuration"]["sources"]
    if len(sources) != 1:
        raise ValueError("This entrypoint requires one training source")
    source = sources[0]
    cfg = source["configuration"]
    count = cfg["max_episodes"] or len(episodes)
    _, val = split_episodes(range(count), val_fraction=cfg["val_fraction"], seed=cfg["split_seed"])
    records, starts, start = [], {}, 0
    for ep in episodes[:count]:
        eid = ep["episode_index"]
        starts[eid] = start
        end = start + ep["length"] - cfg["drop_tail_action_chunks"] * cfg["action_horizon"]
        records.extend(
            SampleRecord(i, eid, "val" if eid in val else "train")
            for i in range(start, max(start, end), cfg["frame_stride"])
        )
        start += ep["length"]
    records = limit_records(records, max_samples=cfg["max_samples"], seed=cfg["split_seed"])
    digest = hashlib.sha256(f'{source["name"]}:{records_digest(records)}\n'.encode()).hexdigest()
    if digest != metadata["extra_metadata"]["cache_records_sha256"]:
        raise ValueError("Reconstructed training records do not match checkpoint identity")
    selected = [
        (i, r) for i, r in enumerate(records)
        if r.split == "val" and (episode_index is None or r.episode_index == episode_index)
    ]
    if not selected or max_samples < 0:
        raise ValueError("No matching validation samples, or invalid max_samples")
    if max_samples and len(selected) > max_samples:
        selected = [selected[i] for i in np.linspace(0, len(selected) - 1, max_samples, dtype=np.int64)]
    return [
        {"cache_index": i, "source": source["name"], "source_index": 0,
         "source_cache_index": i, "dataset_index": r.dataset_index,
         "episode_index": r.episode_index, "frame_index": r.dataset_index - starts[r.episode_index]}
        for i, r in selected
    ], digest


def normalize_quantile(values, stats):
    values = np.asarray(values, dtype=np.float32)
    lo, hi = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    if values.shape[-1] != len(lo) or lo.shape != hi.shape:
        raise ValueError("Normalization dimension mismatch")
    return np.asarray((values - lo) / (hi - lo + 1e-6) * 2.0 - 1.0, dtype=np.float32)


def history_indices(frame, window, stride):
    return np.maximum(0, frame - np.arange(window - 1, -1, -1) * stride)


def prepare_samples(args, metadata, selected, digest):
    import jax
    import jax.numpy as jnp
    import pyarrow.parquet as pq
    from PIL import Image

    from deploy_pi05.frs_inference.encoder_checkpoint import load_tactile_encoder
    from train_encoder.utils.image_dataset import resize_with_pad
    from train_encoder.utils.resnet import encode_resnet18

    info = json.loads((args.dataset_root / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1" or info["video_path"] is not None:
        raise ValueError("This reader expects v2.1 parquet-embedded RGB images")
    action_key = "action" if "action" in info["features"] else "actions"
    keys = ("observation.images.tactile_left_1", "observation.images.tactile_right_1")
    config, extra = metadata["decoder_config"], metadata["extra_metadata"]
    source_cfg = extra["cache_configuration"]["sources"][0]["configuration"]
    if not source_cfg["use_quantile_norm"]:
        raise ValueError("This reader requires training quantile normalization")
    if args.norm_stats.parent.name != source_cfg["norm_stats_asset_id"]:
        raise ValueError("Normalization asset ID differs from the training checkpoint")
    stats = json.loads(args.norm_stats.read_text())["norm_stats"]
    bundle = load_tactile_encoder(args.encoder_dir)
    enc_cfg = bundle.metadata["tactile_clip_config"]
    if enc_cfg["embedding_dim"] != config["resnet_embedding_dim"]:
        raise ValueError("Encoder embedding dimension mismatch")
    image_size = enc_cfg["tactile_image_size"]
    variables = bundle.params["tactile_resnet"]

    @jax.jit
    def encode(images):
        return encode_resnet18(variables, images.astype(jnp.float32) / 255.0,
                               train=False, embedding_dim=config["resnet_embedding_dim"])[0]

    gt, states, tactile, file_hashes = [], [], [], {}
    for eid in sorted({row["episode_index"] for row in selected}):
        rows = [row for row in selected if row["episode_index"] == eid]
        path = args.dataset_root / info["data_path"].format(
            episode_chunk=eid // info["chunks_size"], episode_index=eid)
        file_hashes[str(path.resolve())] = file_sha256(path)
        table = pq.read_table(path, columns=[action_key, "observation.state", "frame_index", "episode_index", "index", *keys])
        frames = np.asarray(table["frame_index"])
        if not np.array_equal(frames, np.arange(len(table))) or not np.all(np.asarray(table["episode_index"]) == eid):
            raise ValueError(f"Unexpected episode/frame indices: {path}")
        actions = np.asarray(table[action_key].to_pylist(), dtype=np.float32)
        state_values = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        windows = [history_indices(row["frame_index"], config["tactile_window"], extra["history_stride"]) for row in rows]
        unique = np.unique(windows)
        images = []
        for frame in unique:
            for key in keys:
                item = table[key][int(frame)].as_py()
                if not item.get("bytes"):
                    raise ValueError("Expected embedded image bytes")
                with Image.open(io.BytesIO(item["bytes"])) as im:
                    images.append(resize_with_pad(np.asarray(im.convert("RGB")), image_size, image_size))
        images = np.stack(images)
        parts = []
        for offset in range(0, len(images), args.encode_batch_size):
            part = images[offset:offset + args.encode_batch_size]
            valid = len(part)
            if valid < args.encode_batch_size:
                part = np.pad(part, ((0, args.encode_batch_size - valid), (0, 0), (0, 0), (0, 0)))
            parts.append(np.asarray(encode(part))[:valid])
        # Match the frozen training embedding cache's float16 storage round-trip.
        embeddings = np.concatenate(parts).astype(np.float16).astype(np.float32).reshape(len(unique), 2, -1)
        for row, window in zip(rows, windows, strict=True):
            f = row["frame_index"]
            if int(table["index"][f].as_py()) != row["dataset_index"]:
                raise ValueError("Global dataset index does not match reconstructed records")
            chunk = actions[f:f + config["action_horizon"]]
            if chunk.shape != (config["action_horizon"], config["action_dim"]):
                raise ValueError("Incomplete action horizon")
            gt.append(normalize_quantile(chunk, stats["actions"]))
            states.append(normalize_quantile(state_values[f], stats["state"]))
            tactile.append(embeddings[np.searchsorted(unique, window)])
        print(f"encoded {len(gt)}/{len(selected)} samples (episode {eid})", flush=True)
    archive = args.output_dir / "prepared_samples.npz"
    np.savez(archive, gt=np.stack(gt), state=np.stack(states), tactile=np.stack(tactile),
             sample_ids=np.array([row["cache_index"] for row in selected], dtype=np.uint32))
    provenance = {
        "selected_samples": selected, "records_sha256": digest,
        "record_identity_verified": True, "dataset_files_sha256": file_hashes,
        "norm_stats_sha256": file_sha256(args.norm_stats),
        "encoder_files_sha256": {p.name: file_sha256(p) for p in args.encoder_dir.glob("*.npz")},
        "encoder_metadata_sha256": file_sha256(args.encoder_dir / "checkpoint.json"),
        "source_action_key": action_key, "tactile_keys": keys,
        "tactile_window": config["tactile_window"], "history_stride": extra["history_stride"],
        "embedding_storage_dtype": "float16",
        "training_data_content_verified": False,
        "dataset_format_note": "HF v2.1 source with embedded images; training used local v3.0 conversion. Record identity matches; converted video/image byte equivalence is not verified.",
        "dataset_download_source": json.loads((args.dataset_root / "download_source.json").read_text()),
    }
    archive.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    return archive


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint-dir", "dataset-root", "encoder-dir", "norm-stats", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--samples-file", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--episode-index", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--encode-batch-size", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=80)
    parser.add_argument("--hutchinson-samples", type=int, default=4)
    parser.add_argument("--hutchinson-seed", type=int, default=0)
    parser.add_argument("--ode-solver", choices=("euler", "fireflow"), default="fireflow")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if min(args.batch_size, args.encode_batch_size, args.num_steps, args.hutchinson_samples, args.bootstrap_samples) <= 0:
        raise ValueError("Batch sizes, steps, probes and bootstrap samples must be positive")
    metadata = verify_checkpoint(args.checkpoint_dir)
    selected, digest = select_records(args.dataset_root, metadata, max_samples=args.max_samples,
                                      episode_index=args.episode_index)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive = args.samples_file or prepare_samples(args, metadata, selected, digest)
    if args.prepare_only:
        print(archive, flush=True)
        return
    import jax
    from deploy_pi05.frs_inference.decoder_checkpoint import load_checkpoint
    from modalities_eval.deco.reporting import write_report
    from modalities_eval.frs.likelihood import FRSLikelihoodEvaluator
    from modalities_eval.frs.loglike_evaluate import _batch_rows

    data_provenance = json.loads(archive.with_suffix(".json").read_text())
    if data_provenance["records_sha256"] != digest:
        raise ValueError("Prepared samples have a different record identity")
    if data_provenance["norm_stats_sha256"] != file_sha256(args.norm_stats):
        raise ValueError("Prepared samples used different normalization statistics")
    if data_provenance["encoder_metadata_sha256"] != file_sha256(args.encoder_dir / "checkpoint.json"):
        raise ValueError("Prepared samples used different encoder metadata")
    for name, expected_hash in data_provenance["encoder_files_sha256"].items():
        if file_sha256(args.encoder_dir / name) != expected_hash:
            raise ValueError("Prepared samples used different encoder parameters")
    if (data_provenance["tactile_window"] != metadata["decoder_config"]["tactile_window"]
            or data_provenance["history_stride"] != metadata["extra_metadata"]["history_stride"]):
        raise ValueError("Prepared samples used a different tactile history")
    with np.load(archive, allow_pickle=False) as data:
        positions = {int(key): pos for pos, key in enumerate(data["sample_ids"])}
        take = [positions[row["cache_index"]] for row in selected]
        gt, state, tactile = (data[key][take] for key in ("gt", "state", "tactile"))
    model, _ = load_checkpoint(args.checkpoint_dir)
    evaluator = FRSLikelihoodEvaluator(model, num_steps=args.num_steps,
        hutchinson_samples=args.hutchinson_samples, hutchinson_seed=args.hutchinson_seed,
        ode_solver=args.ode_solver, check_roundtrip=True)
    rows = []
    for start in range(0, len(selected), args.batch_size):
        batch = selected[start:start + args.batch_size]
        stop = start + len(batch)
        full, ablated = jax.device_get(evaluator.evaluate(gt[start:stop], tactile[start:stop], state[start:stop],
            sample_ids=np.array([row["cache_index"] for row in batch], dtype=np.uint32)))
        rows.extend(_batch_rows(batch, [row["frame_index"] for row in batch], full, ablated))
        print(f"evaluated {stop}/{len(selected)} samples", flush=True)
    provenance = {
        **data_provenance, "selected_samples": selected,
        "checkpoint_dir": str(args.checkpoint_dir.resolve()), "checkpoint_epoch": metadata["epoch"],
        "checkpoint_params_sha256": file_sha256(args.checkpoint_dir / "params.npz"),
        "checkpoint_files_verified": True,
        "checkpoint_download_source": json.loads((args.checkpoint_dir / "download_manifest.json").read_text()),
        "prepared_samples_sha256": file_sha256(archive),
        "evaluation_scope": "frs_only_gaussian_base", "is_deployment_pipeline_likelihood": False,
        "base_distribution": "assumed elementwise N(0,I); not verified against VLA reverse latents",
        "action_shape": list(gt.shape[1:]), "action_event_size": int(np.prod(gt.shape[1:])),
        "action_space": "full 10D normalized decoder output before deployment replaces gripper; not an arm9 marginal likelihood",
        "split": "val", "validation_is_exploratory": True,
        "ablation_semantics": {"tactile": "zero two post-GRU/projected tokens", "state": "zero post-LayerNorm/MLP state token"},
        "skipped_modality_reasons": {key: "No direct FRS conditioning path; upstream VLA base density is not modeled."
                                     for key in ("vision", "language_prompt")},
        "ode_direction": "GT t=1 to base t=0", "ode_solver": args.ode_solver,
        "num_steps": args.num_steps, "hutchinson_samples": args.hutchinson_samples,
        "contribution_definition": "logp_GT_full - logp_GT_ablated",
        "roundtrip_diagnostics": {modality: {f"{prefix}_{stat}_roundtrip_mse": float(fn(
            [row[f"{prefix}_roundtrip_mse"] for row in rows if row["modality"] == modality]))
            for prefix in ("full", "ablated") for stat, fn in (("mean", np.mean), ("max", np.max))}
            for modality in ("tactile", "state")},
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "jax_version": jax.__version__,
    }
    paths = write_report(rows, output_dir=args.output_dir, bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=0, provenance=provenance, model_label="Pi0.5 FRS (Gaussian base)",
        additional_sample_columns=("cache_index", "source_index", "source_cache_index", "dataset_index",
                                   "full_roundtrip_mse", "ablated_roundtrip_mse"))
    print(json.dumps({key: str(value) for key, value in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
