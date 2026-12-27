# Pi0.5 FRS training

This directory is the standalone training project for the three-stage Pi0.5 flow-steering
pipeline: tactile embedding precomputation, Pi0.5 action-cache preparation, and FRS decoder
training. On `/workspace`, it uses `/workspace/venvs/pi05_frs_train` for training and
`/workspace/venvs/lerobot_data_tools` for LeRobot dataset download/conversion. Both are
separate from the pure-vision Pi0.5 training and deployment environments.

The current flow-matching configurations are:

| Configuration | Objective | Loss terms |
| --- | --- | --- |
| `configs/train_pi05_frs_right.yaml` | `composite_gated` (right hand) | 5 |
| `configs/train_pi05_frs_bimanual_gated.yaml` | `bimanual_gated` (both hands, default) | 5 |

Both use `composite_fm + 4 * decode + 0.5 * low_safety + 4 * rank + 2 * repair`.
The former scalar `gated` configuration has been removed. The separate v3 configurations
use `learned_residual_gated`; they do not define the flow-matching objective described here.

For the matched single-hand decode/GT-endpoint ablations and complete raw-data exports,
see [ABLATION.md](ABLATION.md).

## Set up and run

Run commands from the repository root. The launcher selects the project training interpreter
(`train/pi05_frs/.venv` by default outside `/workspace`),
puts `train/pi05_frs/src` before the repository on `PYTHONPATH`, and then changes into this project.

```bash
cd /workspace/FRS_Tact
bash scripts/setup_env.sh --pi05_frs_train

# Download the dataset used by the default bimanual configuration.
bash scripts/download_data.sh --dataset two_tubes_03

# Edit the /workspace examples first, then run a dependency-light preflight.
bash train/pi05_frs/scripts/start_frs_pi05_train.sh --check \
  train/pi05_frs/configs/train_pi05_frs_bimanual_gated.yaml

# tmux is used when available.
bash train/pi05_frs/scripts/start_frs_pi05_train.sh \
  train/pi05_frs/configs/train_pi05_frs_bimanual_gated.yaml

# Force the same ordered pipeline in the current terminal.
FRS_FOREGROUND=1 bash train/pi05_frs/scripts/start_frs_pi05_train.sh \
  train/pi05_frs/configs/train_pi05_frs_bimanual_gated.yaml
```

The normal pipeline validates the complete schema and all input paths, performs a Pi0.5
checkpoint/GPU shape smoke, and runs the three stages in order. A failed stage stops the pipeline.
`--check` stops before output/cache directory creation, JAX import, GPU initialization, model
loading, or tmux. Each foreground run creates one timestamped
`frs_training.output/pipeline_YYYYmmdd_HHMMSS.log`. Set `FRS_TMUX_SESSION` to choose the tmux
session name; attach with `tmux attach -t <name>`.

### Right-hand single-arm training

`configs/train_pi05_frs_right.yaml` is the independent right-hand configuration. Its fixed
contract is 7D `observation.state`, 10D `action`, one right-wrist visual stream, and tactile keys
`tactile_left_1`, `tactile_right_1` in that order. The `_1` suffix selects the right robot arm,
while `left` and `right` select the two tactile faces on that hand. It is configured for the smaller
`KaiyueChen/insert_01` repair set and the LoRA checkpoint
`KaiyueChen/pi05_task3_0830_1w`; set the tactile-encoder path before starting it.

```bash
# Download the pure-vision checkpoint to the path used by the YAML.
FRS_CHECKPOINT_ROOT=/workspace/FRS_Tact/checkpoints \
  bash scripts/download_ckpt.sh KaiyueChen/pi05_task3_0830_1w

# Dependency-light input/configuration check.
bash train/pi05_frs/scripts/start_frs_pi05_right_train.sh --check

# Run tactile precompute, Pi0.5 action-cache generation, and FRS training.
bash train/pi05_frs/scripts/start_frs_pi05_right_train.sh
```

The right-hand Pi0.5 checkpoint itself must use `action_dim: 10`, and its norm statistics must
come from the same 7D-state/10D-action fine-tune. A dual-arm Pi0.5 checkpoint or dual-arm FRS
checkpoint cannot be reused by only changing the profile. The right-hand decoder is explicitly
configured with two tactile tokens. Rebuild the tactile embedding cache and retrain FRS after any
tactile-key change; the VLA action cache can be reused because its `camera1` mapping is unchanged.
Its `composite_gated` objective follows the bimanual endpoint
design with a scalar Gate: low/mid/high Gate maps to VLA/mixed/GT endpoint, then one FM loss is
computed. Decode supervision uses the same VLA/mixed/GT weighting; high-Gate rank/repair and
low-Gate safety constraints remain enabled.
With `write_plots: true`, every validation event refreshes `training_curves.png`,
`training_overview.png`, `single_hand_behavior.png`, `gate_diagnostics.png`, and
`single_hand_action_examples.png` in the run output directory. The right-hand configuration uses
`eval_every: 5`, so these files first appear after epoch 5 and are then overwritten at epochs
10, 15, and so on with the latest validation result.

### Task4 press, right-hand v3 training

`configs/train_pi05_frs_right_press_v3.yaml` copies the insert v3 training hyperparameters
and uses `KaiyueChen/press_01` with `KaiyueChen/pi05_task4_0830_6k`. It keeps the frozen
right-hand two-face tactile encoder and the `learned_residual_gated` objective, with separate
press action-cache, tactile-cache, and training-output directories. It starts a new FRS run
with `resume: false` and `resume_from: null`.

The configured norm asset is `press_0102`, matching the repository's task4 plain-vision
deployment configuration. Confirm that the downloaded checkpoint contains
`assets/press_0102/norm_stats.json`; use the checkpoint's original statistics even though
this FRS run uses only `press_01`. The dataset root must contain the complete LeRobot v3
dataset, including both right-hand tactile video streams.

```bash
cd /workspace/FRS_Tact

# Prepare missing inputs; the dataset command also performs supported v2.1 -> v3.0 conversion.
FRS_CHECKPOINT_ROOT=/workspace/FRS_Tact/checkpoints \
  bash scripts/download_ckpt.sh KaiyueChen/pi05_task4_0830_6k
bash scripts/download_data.sh --dataset press_01

bash train/pi05_frs/scripts/start_frs_pi05_right_press_v3_train.sh --check
bash train/pi05_frs/scripts/start_frs_pi05_right_press_v3_train.sh
```

The shortcut defaults to tmux session `frs_pi05_press_v3_train` and runs the same ordered
pipeline: checkpoint smoke, tactile embeddings, Pi0.5 action cache, then FRS training.

### Physical bimanual training

`configs/train_pi05_frs_bimanual_gated.yaml` is the independent configuration for the fixed
physical bimanual objective. After replacing its `/workspace` example paths with the deployment
machine's assets, run it with:

```bash
bash train/pi05_frs/scripts/start_frs_pi05_train.sh \
  train/pi05_frs/configs/train_pi05_frs_bimanual_gated.yaml
```

This configuration uses a native 20-dimensional Pi0.5 model; the bimanual contract also supports
a padded 32-dimensional model. No other action width is valid. It optimizes the
first 20 physical dimensions independently per wrist: left `0:10` and right `10:20`. For a 32D
model, the remaining 12D padded tail uses the frozen Pi0.5/VLA endpoint and is excluded from every
bimanual loss, aggregate metric, checkpoint tie-break, visualization, and deployment safety
decision.
Per-wrist Gate values choose loss targets and auxiliary weighting only; Gate is not a decoder
input.

The tactile streams have a fixed semantic basename order: `tactile_left_0`,
`tactile_right_0`, `tactile_left_1`, `tactile_right_1`. Training, resume, standalone evaluation,
and deployment validate this order, and bimanual checkpoints record it in objective metadata.

For a bimanual run, the stable diagnostic artifact names are `training_overview.png`,
`bimanual_behavior.png`, `gate_diagnostics.png`, and `bimanual_action_examples.png`. Training and
standalone evaluation independently attempt the complete set when plotting is enabled. Evaluation
of `<run>/best` or `<run>/last` prefers `<run>/history.csv`; when no run history is available it
writes `evaluation_snapshot_history.csv` so overview and behavior plots are still generated from
the evaluation result.

## Configuration paths

The launcher and all three stage tools default to `configs/train_pi05_frs_bimanual_gated.yaml`.
For right-hand training, use `scripts/start_frs_pi05_right_train.sh` or explicitly pass
`configs/train_pi05_frs_right.yaml`. Absolute paths are recommended; relative local
paths are resolved from the repository root. URL values such as `gs://...` remain strings and are
never converted through `Path`.

- `checkpoint`: Pi0.5 checkpoint URL or a local directory containing `params/`.
- `datasets[].root`: a complete LeRobot v3 dataset containing info/tasks/stats/episodes metadata,
  every referenced data parquet, and all referenced video assets; `repo_id`, `action_key`, and
  `rename_map` describe its identity and source columns.
- `action_cache.root`: parent of one sanitized `repo_id` subdirectory per dataset.
- `tactile_embedding_cache.root`: parent of per-dataset, per-frame frozen ResNet embeddings.
- `model.tactile_encoder_path`: checkpoint produced by the repository's `train/encoder` project.
- `model.camera_map`: Pi0.5 image slots mapped to post-rename dataset observation keys.
- `norm_stats.dir` and `norm_stats.asset_id`: the exact statistics used by cache generation and
  deployment.
- `frs_training.output`: history, plots, `last`, `best`, and pipeline logs.
- `frs_training.resume` / `resume_from`: resume transactionally from `<output>/last`, or from an
  explicit checkpoint asset root that does not overlap any writable output/cache root.

Boolean YAML fields are strict: use unquoted `true` and `false`, not strings or `0`/`1`.

## Cache provenance and resume

Embedding and action caches record dataset, revision, checkpoint/config, selection, and shape
provenance. A complete matching cache is skipped; an incomplete matching cache resumes. A mismatch
is rejected instead of overwriting existing data. Use a new cache root for changed inputs, or use
the precompute tool's explicit `--overwrite` only when replacement is intentional.

To resume decoder training from the same transactional output, set `frs_training.resume: true` so
the loader pins the immutable generation currently referenced by `<output>/last` before any write.
For a checkpoint from another run, copy or pin it outside every writable output/cache root and set
`frs_training.resume_from` to that directory. Completed cache stages remain skip/resume safe and
the decoder restores compatible parameters and optimizer state.
The bimanual objective additionally requires the exact 20D-or-32D objective metadata, including
its per-wrist slices, fixed tactile-key basename order, Gate semantics, and padded-tail policy.
Scalar/legacy checkpoints do not contain that contract and cannot resume as bimanual; start a new
bimanual output directory instead.
Each save first writes and verifies an immutable generation under
`<output>/.checkpoint-generations/`, then atomically switches the `last` or `best` symlink. Tools
may consume those aliases directly. When copying a checkpoint outside its output directory,
dereference the symlink so the canonical metadata, parameters, and optimizer files travel together.
Because the protected deployment loader opens metadata and parameters separately, never point
deployment at the mutable `last` or `best` alias while training can update it. Resolve the alias to
its immutable `.checkpoint-generations/<generation>` directory (or use a dereferenced copy) and put
that pinned path in the deployment configuration.

## Manual stages and evaluation

The launcher is preferred, but each stage can be invoked with the same environment:

```bash
cd /home/typhon/FRS_Tact/train/pi05_frs
export PYTHONPATH="$PWD/src:$(dirname "$(dirname "$PWD")")${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONSAFEPATH=1

.venv/bin/python -m train.pi05_frs.tools.precompute_tactile_embeddings \
  --config configs/train_pi05_frs_bimanual_gated.yaml
.venv/bin/python -m train.pi05_frs.tools.prepare_frs_pi05_cache \
  --config configs/train_pi05_frs_bimanual_gated.yaml
.venv/bin/python -m train.pi05_frs.tools.train_frs \
  --config configs/train_pi05_frs_bimanual_gated.yaml
```

Evaluate one configured dataset/cache against a saved decoder checkpoint:

Evaluation resolves images from the dataset repository ID recorded in the action-cache manifest
(or the explicit `--dataset-repo-id` override) through the inherited dataset loader. The current
loader does not accept a local dataset-root override.

```bash
PINNED_DECODER_CHECKPOINT="$(
  readlink -f /workspace/frs_two_tubes_03/run_bimanual_gated_two_tubes_03_0824_02/best
)"
.venv/bin/python -m train.pi05_frs.evaluate \
  --cache-dir /workspace/frs_two_tubes_03/action_cache_two_tubes_03_slerpflow_k50_state_v3/KaiyueChen/two_tubes_03 \
  --dataset-repo-id KaiyueChen/two_tubes_03 \
  --tactile-encoder-dir /workspace/FRS_Tact/checkpoints/encoder_ckpt_0824 \
  --checkpoint-dir "${PINNED_DECODER_CHECKPOINT}" \
  --output-dir /workspace/frs_two_tubes_03/run_bimanual_gated_two_tubes_03_0824_02/evaluation
```

## Deployment handoff and project boundary

After evaluation, point `deploy/pi05/configs/deploy_pi05_frs.yaml` at the selected FRS decoder,
the same tactile encoder, Pi0.5 checkpoint, norm stats, dimensions, camera map, and decoder solver.
Then follow `deploy/pi05/README.md`; training does not start or modify a robot client.
For bimanual deployment, hand off a pinned bimanual checkpoint generation together with the
matching 20D or 32D configuration and assets; the deployment runtime validates the checkpoint's
fixed 20D physical-action and tactile-order metadata before loading it.

Encoder training remains in `train/encoder`, and modality analysis remains outside this project.
This package consumes their stable outputs only. It does not contain deployment clients, encoder
training, SmolVLA training, or general modality-analysis workflows.

## Verification status

### Automated mock/CPU verification

The migration verification covers shell syntax, the isolated offline lock and frozen environment,
source hashes and project boundaries, dependency-light preflight behavior, and the complete Python
test suite. The tests use CPU-sized decoder models and synthetic/mock data to exercise forward,
loss, one optimizer step, checkpoint save/restore, deployment-runtime loading, real spawned tactile
workers, exact three-stage ordering, failure-stop behavior, and cache resume/provenance contracts.
These checks validate integration contracts; they are not evidence of a production dataset run or
a completed GPU training job.

### Real GPU/data/checkpoint verification

The real three-stage GPU pipeline has not been run as part of this migration handoff. The checked-in
configuration intentionally retains `/workspace` example paths, and those paths must be replaced
with the deployment machine's real Pi0.5 checkpoint, LeRobot v3 datasets, tactile encoder, norm
statistics, cache roots, and output directory. On that machine, first run the launcher with
`--check`, confirm a GPU is visible and every asset passes preflight, then run a bounded cache/training
smoke before starting the full job. Preserve the resulting pipeline log and checkpoint/evaluation
metadata as the evidence for that real run.
