# FRS modality intervention evaluation

For Pi0.5 right-arm two-face `composite_gated` flow checkpoints, use
`python -m modalities_eval.frs.pi05_loglike_evaluate`. This entrypoint reads
the original Hugging Face v2.1 parquet dataset, reconstructs the checkpoint's
training record digest and validation split, and uses its original quantile
normalization asset and frozen tactile encoder. Example:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -m modalities_eval.frs.pi05_loglike_evaluate \
  --checkpoint-dir checkpoints/frs/pi05_frs_insert_01_right_two_face_arm9_epoch10 \
  --dataset-root data/frs_eval/insert_01 \
  --encoder-dir checkpoints/encoder/encoder_ckpt_0824 \
  --norm-stats checkpoints/model/pi05_task3_0830_1w/assets/insert_0102_train90/norm_stats.json \
  --output-dir eval_outputs/frs_loglike/insert01_arm9_epoch10_fireflow80_hutch4_n100 \
  --max-samples 100 --num-steps 80 --hutchinson-samples 4 --batch-size 4
```

The local download records (`download_manifest.json` for FRS and
`download_source.json` for the dataset) retain the pinned Hugging Face revisions.
The sole plot is `contribution.png`: each modality's total-contribution curve
and overall/positive-only/negative-only mean bars share one row. No separate
log-likelihood or component plots are written. CSV/JSON retain all raw metrics.
Use `--samples-file <previous-output>/prepared_samples.npz` to reuse the same
encoded observations for integration/probe stability checks. Prepared samples
contain GT actions, state and tactile embeddings, without VLA predictions or
cached reverse latents. Checkpoint file checksums are verified before the
deployment inference loader restores the decoder; optimizer pickle trees are
not needed for inference.

This measures the full 50×10 decoder density under an assumed Gaussian base,
before deployment replaces the gripper with the VLA output. It is neither an
arm9 marginal density nor full-pipeline likelihood. Tactile/state tokens are
ablated; vision/language remain N/A. Record identity is checked, but byte/content
equivalence between the HF v2.1 images and training's converted v3.0 videos is
not established. `learned_residual_gate` checkpoints are rejected.

For the separate **logp-style** evaluator, see [LIKELIHOOD.md](LIKELIHOOD.md).
`python -m modalities_eval.frs.loglike_evaluate` inverts GT actions through FRS
and evaluates a standalone CNF with an explicitly assumed Gaussian base. It
supports tactile/state null-token ablations and reports vision/language as N/A,
not as measurements of the full VLA -> reverse -> FRS pipeline's contribution.
The MSE evaluator documented below remains a separate, unchanged metric.

Run the modality evaluation against a trained FRS checkpoint with gated-training provenance:

```bash
PYTHONPATH=.:tests uv run --no-sync python -m modalities_eval.frs.evaluate \
  --config train_smolvla_frs/configs/train_frs.yaml \
  --checkpoint-dir /path/to/frs/best \
  --output-dir eval_outputs/frs_modalities \
  --allow-unverified-provenance
```

Existing checkpoints require the explicit `--allow-unverified-provenance`
override.  Their metadata verifies cache record identity and configuration,
plus compatible model/cache shapes and tactile settings, but it does not carry
strong content hashes for the action arrays, tactile embedding arrays, or
tactile encoder contents.  Without the flag the evaluator fails closed.  With
the flag, `summary.json` records `provenance.status` as
`configuration_only`, `strong_content_hashes_verified` as `false`,
`override_used` as `true`, and includes the remaining warning.  The override
does not make those contents verified.

The command evaluates the configured validation split by default.  It writes
`per_sample.csv`, `per_episode.csv`, `summary.json`, and `contribution.png` to
the output directory.  The per-episode file averages samples within each
condition/source/episode group.  The plot reports 95% confidence intervals
from an episode-cluster bootstrap, so repeated samples from an episode remain
together when resampled.  The bootstrap preserves row-weighted means: it
resamples episode clusters and divides selected per-cluster sums by selected
row counts.  Within each condition and training-label stratum, every metric
uses the same resampled episode draws.

`w` is a training-only supervision and reporting label.  Every evaluation
decode uses decoder input v2—the action base, tactile tokens, and optional
state token—and never passes `w` or a gate value.  Checkpoints must therefore
declare `decoder_input_version: 2`.  Legacy checkpoints with
`decoder_config.gate_conditioning: true` are incompatible, are not converted
automatically, and must be retrained before evaluation.

`contribution` is `MSE(condition) - MSE(full)`.  A positive contribution means
the intervention made the decoded action less accurate than the full tactile
input, which is evidence that the removed or altered tactile information was
helpful for that sample.  A negative value means the intervention was more
accurate under this metric; it is not by itself evidence of causality.

Baseline interventions replace the tactile window with the episode baseline.
They affect the decoder only through tactile content; `w` is a reporting label
and never a decoder input.

The `val` split is exploratory only: use it to inspect interventions and choose
follow-up hypotheses, not as a final confirmatory result.  Confirm claims on a
separate held-out evaluation split that was not used to tune the checkpoint,
interventions, or analysis choices.
