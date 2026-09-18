# DECO modality contribution evaluation

This evaluator applies the repository's likelihood-ablation definition to a
PyTorch DECO checkpoint. For modality `m`, the per-sample contribution is

```text
C_m = log p(a_GT | all conditions) - log p(a_GT | conditions without m)
```

A positive value means that the modality raises the likelihood of the recorded
ground-truth action chunk. A negative value means that the complete model gives
that chunk lower likelihood than the ablated model. This is a paired
counterfactual score, not a causal attribution or a Shapley value.

## What is evaluated

DECO trains the interpolation

```text
x_t = (1 - t) a_GT + t epsilon,   v_target = epsilon - a_GT.
```

The evaluator therefore integrates the normalized ground-truth action from
`t=0` to the standard-normal base at `t=1`. It uses Euler or the repository's
FireFlow modified-midpoint solver and estimates `div(v)` with reverse-mode
Rademacher Hutchinson probes. The same random probes are reused for the full
and ablated integrations. The reported density is

```text
log p(a_GT | condition) = log N(x_1; 0, I) + integral_0^1 div(v_t) dt.
```

Only samples with a complete action horizon are included: repeated padding near
episode ends does not define a valid chunk density. A capped evaluation is
spread uniformly across all eligible positions in the split, rather than taken
only from the first episode.

The interventions are:

- `vision`: set the encoded multi-camera tokens to zero.
- `tactile`: skip Stage2 tactile cross-attention while retaining the learned PI
  adapters.
- `state`: set the encoded proprioceptive-state condition to zero.
- `language_prompt`: set the discrete task embedding to zero.

DECO has no tokenizer or text encoder. `language_prompt` is therefore only a
proxy for the discrete `task_index` conditioning path. It is skipped by default
when the checkpoint has `use_task_condition=false`; use `--strict-modalities`
to turn that into an error. Likewise, tactile is unavailable for Stage1.

## Run

Use a training `.pt` checkpoint, not an exported `.ts` deployment artifact:

```bash
uv run --frozen python -m modalities_eval.deco.evaluate \
  --checkpoint /path/to/deco_stage2_best.pt \
  --dataset-source /path/to/lerobot-v21-root-or-manifest.json \
  --split val \
  --modalities vision tactile language_prompt state \
  --ode-solver fireflow \
  --num-steps 20 \
  --hutchinson-samples 1 \
  --batch-size 2 \
  --max-samples 100 \
  --output-dir eval_outputs/deco_modalities
```

For a real frame-wise curve like the SmolVLA modality plotting script, select
one episode explicitly:

```bash
uv run --frozen python -m modalities_eval.deco.evaluate \
  --checkpoint /path/to/deco_stage2_best.pt \
  --dataset-source /path/to/lerobot-v21-root-or-manifest.json \
  --episode-index 384 \
  --episode-start-frame 0 \
  --episode-frame-stride 10 \
  --max-samples 100 \
  --output-dir eval_outputs/deco_episode_384
```

For a single-root 7D-state/10D-action dataset, the evaluator reuses the
checkpoint's explicit `state_action_profile` so handedness is never inferred
from dimensions alone. If the checkpoint was trained from a multi-root
manifest and evaluation intentionally targets only one source, pass
`--allow-dataset-mismatch`; the report records both dataset identities and the
mismatch override.

For the final experiment, first run a solver/probe convergence check on a fixed
subset, for example comparing 20 versus 40 steps and 1 versus 4 Hutchinson
probes. Increase `--batch-size` only as GPU memory permits; likelihood
evaluation differentiates the velocity with respect to every action element.

Outputs:

- `per_sample.csv`: full and ablated logp, contribution, Gaussian-base term,
  and divergence term.
- `per_episode.csv`: episode-level means.
- `contribution_sign_summary.csv`: positive/negative counts, conditional
  means, non-cancelling positive/negative parts, absolute mean, and
  cancellation fraction.
- `summary.json`: overall, per-source, and per-task modality means, medians,
  positive fractions, and 95% episode-cluster bootstrap confidence intervals,
  plus ranking and full provenance.
- `contribution.png`: one combined figure, with one row per modality. The left
  panel shows total contribution per sample and its overall mean; the right
  panel shows overall/positive-only/negative-only means with sample counts and
  an overall 95% episode-cluster interval. Both panels use the same total
  contribution values. An absent sign group is marked N/A. Separate likelihood,
  component and duplicate contribution figures are no longer produced; their
  old named files are removed from the output directory after this figure saves.

The signed mean can hide cancellation. The report therefore distinguishes:

```text
mean_positive_contribution = mean(C | C > 0)
mean_negative_contribution = mean(C | C < 0)
mean_positive_part = mean(max(C, 0))
mean_negative_part = mean(min(C, 0))
mean_contribution = mean_positive_part + mean_negative_part
```

Absolute logp is reported in normalized action coordinates. The normalization
Jacobian is the same for every ablation, so it cancels exactly in `C_m`.
