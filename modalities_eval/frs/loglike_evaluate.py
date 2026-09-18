"""Evaluate standalone FRS logp(tactile,state), assuming a standard-normal base.

The cached VLA-inverted x_base is NOT the inverse of a GT action through FRS.
It is deliberately not used to score GT likelihoods here. No full-pipeline
visual/language contribution is inferred from this surrogate base assumption.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalities_eval.frs.evaluate import load_evaluation_context


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="FRS training YAML (not parameter inventory)."
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("eval_outputs/frs_loglike"))
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--max-samples", type=int, default=100, help="Uniformly cap selected cache records; 0 means all."
    )
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--episode-index", type=int, default=None)
    parser.add_argument("--source-name", default=None, help="Dataset repo_id to disambiguate episode IDs.")
    parser.add_argument("--episode-start-frame", type=int, default=0)
    parser.add_argument("--episode-frame-stride", type=int, default=10)
    parser.add_argument("--num-steps", type=int, default=80)
    parser.add_argument("--ode-solver", choices=("euler", "fireflow"), default="fireflow")
    parser.add_argument("--hutchinson-samples", type=int, default=4)
    parser.add_argument("--hutchinson-seed", type=int, default=0)
    parser.add_argument("--check-roundtrip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--modalities", nargs="+", default=["vision", "tactile", "language_prompt", "state"])
    parser.add_argument("--strict-modalities", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--allow-unverified-provenance", action="store_true")
    return parser


def select_cache_indices(context, args):
    """Select before decoding images; retain the training cache's episode split."""
    if args.max_samples < 0 or args.sample_stride <= 0:
        raise ValueError("max_samples must be nonnegative and sample_stride positive")
    if args.episode_start_frame < 0 or args.episode_frame_stride <= 0:
        raise ValueError("episode start must be nonnegative and frame stride positive")
    if args.episode_index is not None and args.episode_index < 0:
        raise ValueError("episode_index must be nonnegative")
    indices = context.pairs.indices(args.split)
    if args.source_name is not None:
        if args.source_name not in context.pairs.source_names:
            raise ValueError(f"Unknown source_name: {args.source_name}")
        sources, _ = context.pairs.source_and_local_indices(indices)
        source_id = context.pairs.source_names.index(args.source_name)
        indices = indices[sources == source_id]
    if args.episode_index is not None:
        episodes = context.pairs.metadata_values(indices, "episode_index")
        indices = indices[episodes == args.episode_index]
        sources, _ = context.pairs.source_and_local_indices(indices)
        if len(np.unique(sources)) > 1:
            raise ValueError("episode_index occurs in multiple sources; set --source-name")
        frames = context.conditioner.episode_frame_indices(indices)
        keep = (frames >= args.episode_start_frame) & (
            (frames - args.episode_start_frame) % args.episode_frame_stride == 0
        )
        indices = indices[keep]
    indices = indices[:: args.sample_stride]
    if args.max_samples and len(indices) > args.max_samples:
        indices = indices[np.linspace(0, len(indices) - 1, args.max_samples, dtype=np.int64)]
    if not len(indices):
        raise ValueError("No cache records match the requested split/source/episode/frame selection")
    return indices


def _batch_rows(metadata, frames, full, ablated):
    rows = []
    for modality, changed in ablated.items():
        for index, meta in enumerate(metadata):
            full_logp = float(full.log_likelihood[index])
            ablated_logp = float(changed.log_likelihood[index])
            full_base = float(full.log_p_base[index])
            ablated_base = float(changed.log_p_base[index])
            full_div = float(full.divergence_integral[index])
            ablated_div = float(changed.divergence_integral[index])
            values = (full_logp, ablated_logp, full_base, ablated_base, full_div, ablated_div)
            if not np.isfinite(values).all():
                raise ValueError(
                    f"Nonfinite FRS likelihood at cache_index={meta['cache_index']} ({modality})"
                )
            roundtrip = {}
            for prefix, result in (("full", full), ("ablated", changed)):
                value = None if result.roundtrip_mse is None else float(result.roundtrip_mse[index])
                if value is not None and not np.isfinite(value):
                    raise ValueError(f"Nonfinite roundtrip MSE at cache_index={meta['cache_index']}")
                roundtrip[f"{prefix}_roundtrip_mse"] = value
            rows.append(
                {
                    **meta,
                    "dataset_position": meta["cache_index"],
                    "frame_index": int(frames[index]),
                    "modality": modality,
                    "full_log_likelihood": full_logp,
                    "ablated_log_likelihood": ablated_logp,
                    "contribution": full_logp - ablated_logp,
                    "full_log_p_base": full_base,
                    "ablated_log_p_base": ablated_base,
                    "delta_log_p_base": full_base - ablated_base,
                    "full_divergence_integral": full_div,
                    "ablated_divergence_integral": ablated_div,
                    "delta_divergence_integral": full_div - ablated_div,
                    **roundtrip,
                }
            )
    return rows


def evaluate(args):
    # Heavy dependencies stay local so --help needs no GPU/model initialization.
    import jax

    # The DECO reporting module is NumPy/Matplotlib-only. Reuse its paired-logp
    # statistics, curve style and three-bar sign summaries with an FRS label.
    from modalities_eval.deco.reporting import write_report
    from modalities_eval.frs.likelihood import FRSLikelihoodEvaluator, resolve_modalities

    if min(args.batch_size, args.num_steps, args.hutchinson_samples, args.bootstrap_samples) <= 0:
        raise ValueError("batch size, integration steps, probes and bootstrap samples must be positive")
    context = load_evaluation_context(
        config_path=args.config,
        checkpoint_dir=args.checkpoint_dir,
        allow_unverified_provenance=args.allow_unverified_provenance,
        build_episode_baselines=False,
    )
    try:
        modalities, skipped = resolve_modalities(
            context.model.config, args.modalities, strict=args.strict_modalities
        )
        for modality, reason in skipped.items():
            print(f"N/A {modality}: {reason}", flush=True)
        print(
            "Scoring FRS with an ASSUMED standard-normal base, not the deployed pipeline density. "
            "First batch includes JAX compilation.",
            flush=True,
        )
        indices = select_cache_indices(context, args)
        evaluator = FRSLikelihoodEvaluator(
            context.model,
            num_steps=args.num_steps,
            hutchinson_samples=args.hutchinson_samples,
            hutchinson_seed=args.hutchinson_seed,
            ode_solver=args.ode_solver,
            check_roundtrip=args.check_roundtrip,
        )
        rows, completed = [], 0
        for batch in context.batches(split=args.split, batch_size=args.batch_size, cache_indices=indices):
            batch_ids, _cached_base, _vla, gt, state, tactile, metadata = batch
            # Only GT is inverted here. Using cached_base would score a different point.
            full, ablated = jax.device_get(
                evaluator.evaluate(
                    gt,
                    tactile,
                    state,
                    sample_ids=batch_ids,
                    modalities=modalities,
                )
            )
            frames = context.conditioner.episode_frame_indices(batch_ids)
            rows.extend(_batch_rows(metadata, frames, full, ablated))
            completed += len(batch_ids)
            print(f"evaluated {completed}/{len(indices)} samples", flush=True)
        diagnostic = {}
        if args.check_roundtrip:
            for modality in modalities:
                selected = [row for row in rows if row["modality"] == modality]
                diagnostic[modality] = {
                    f"{prefix}_{stat}_roundtrip_mse": float(
                        function([row[f"{prefix}_roundtrip_mse"] for row in selected])
                    )
                    for prefix in ("full", "ablated")
                    for stat, function in (("mean", np.mean), ("max", np.max))
                }
        provenance = {
            **dict(context.provenance),
            "evaluation_scope": "frs_only_gaussian_base",
            "is_deployment_pipeline_likelihood": False,
            "base_distribution": "assumed elementwise standard normal; cache base distribution not verified",
            "base_distribution_verified_against_deployment": False,
            "conditional_density": "p_FRS(a | tactile, state); not p_pipeline(a | vision, language, tactile, state)",
            "checkpoint_dir": str(args.checkpoint_dir.resolve()),
            "training_config": str(args.config.resolve()),
            "cache_records_sha256": context.pairs.manifest["records_sha256"],
            "action_space": "cached normalized action chunks (same coordinates in full and ablated conditions)",
            "action_shape": [context.model.config.action_horizon, context.model.config.action_dim],
            "split": args.split,
            "validation_is_exploratory": args.split == "val",
            "selection": "split/source/episode filter, stride, then uniform cap over cached records",
            "selected_cache_indices": indices.tolist(),
            "selected_sample_count": len(indices),
            "arguments": {
                key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
            },
            "requested_modalities": list(args.modalities),
            "evaluated_modalities": list(modalities),
            "skipped_modality_reasons": skipped,
            "ablation_semantics": {
                "tactile": "zero four post-GRU/projected tactile tokens; retain token slots and state",
                "state": "zero post-LayerNorm/MLP state token; retain token slot and tactile",
            },
            "ablation_is_marginalization": False,
            "ode_direction": "GT at FRS t=1 to base at t=0, negative dt",
            "logp_definition": "log_N(z_FRS_inverse_GT) + integral_1_to_0 div(v_FRS) dt",
            "contribution_definition": "logp_GT_full - logp_GT_ablated",
            "ode_solver": args.ode_solver,
            "num_steps": args.num_steps,
            "divergence_estimator": "paired Rademacher Hutchinson JVP, sample-ID/step/probe keyed",
            "hutchinson_samples": args.hutchinson_samples,
            "hutchinson_seed": args.hutchinson_seed,
            "numerical_density": "continuous ODE approximation, not exact finite-step solver log determinant",
            "roundtrip_diagnostics": diagnostic,
            "bootstrap": "sample-weighted, source+episode clustered",
            "jax_version": jax.__version__,
        }
        return write_report(
            rows,
            output_dir=args.output_dir,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            provenance=provenance,
            model_label="FRS (Gaussian base)",
            additional_sample_columns=(
                "cache_index",
                "source_index",
                "source_cache_index",
                "dataset_index",
                "full_roundtrip_mse",
                "ablated_roundtrip_mse",
            ),
        )
    finally:
        context.close()


def main(argv=None):
    artifacts = evaluate(build_parser().parse_args(argv))
    print(json.dumps({name: str(path) for name, path in artifacts.items()}, indent=2))


if __name__ == "__main__":
    main()
