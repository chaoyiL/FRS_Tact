VLA-Touch inference source provenance

Source package: https://huggingface.co/wjstx/VLA-Touch-FRS-Tact
Package revision: 0e3547c20ce81eaf31cbe9de4823ec4ea014988c
Retrieved through https://hf-mirror.com; selected source Git blob IDs and sizes
were checked against the package tree. Full source fetch manifest is retained
in UPSTREAM_SOURCE.json (69 small files; 448,200 bytes).

Original VLA-Touch: https://github.com/jxbi1010/VLA-Touch
Revision: c9f970366387fc23f1d64a48a7827d3263410d89
License: MIT, Copyright (c) 2025 Jianxin Bi.
Retained notice: deploy/vlatouch/inference/LICENSE.VLA-Touch.

Original RDT: https://github.com/thu-ml/RoboticsDiffusionTransformer
Revision: cd79363a1387e8f81c7724d070ef7e45fd23150f
License: MIT, Copyright (c) 2024 TSAIL group.
Retained notice: deploy/vlatouch/vendor/rdt/LICENSE.

Inference adaptation:
- inference/controller.py keeps the supplied train_vla_touch/model.py module
  structure, parameters, normalization buffers and published stochastic
  interpolant sampler; removes only the unused training loss method.
- inference/unet.py retains the supplied vendored UNet unchanged.
- inference/features.py retains the training-compatible DINO preprocessing
  and reference-frame tactile optical-flow features; changes only the rgb
  import to an inference-only helper.
- inference/rdt.py preserves trained unified state/action slots, masks,
  encoder order, camera history, state normalization and action unnormalization.
  It adds runtime encoder path overrides, local-files-only propagation and
  optional exact-prompt precomputed T5 embeddings.
- vendor/rdt retains only models/rdt_runner.py, models/rdt/model.py,
  models/rdt/blocks.py and models/hub_mixin.py. Package-local imports avoid a
  global models package collision. Obsolete proxies/resume_download arguments
  are optional and are not passed to huggingface_hub 1.x downloads; all local
  checkpoint loading is covered by a small local-weight compatibility test.
- policy.py verifies original controller sidecar and embedded contracts plus
  frozen RDT adapter identity before applying runtime path overrides to copies.
  It loads the original EMA tensors strictly and never changes checkpoint JSON.
  Vision planning receives both named wrist views for dual-arm checkpoints and
  only camera1 (right wrist) when camera0 is the trained black placeholder.
- octopi.py retains the optional supplied property-regression provider with
  inference-only rgb imports; no Octopi weights are included. It requires
  external Octopi source, trained property weights and a compatible CLIP stack.

Runtime path keys:
rdt_checkpoint, rdt_source_root, dinov2_model, siglip_model, text_model,
text_embeddings, local_files_only.
Default RDT checkpoint is the task's sibling rdt/best when available.
Default RDT source is the bundled vendor/rdt directory.
Default local_files_only is true.

Optional text_embeddings NPZ format (allow_pickle=False):
instructions: Unicode array [N] of exact instruction strings.
embeddings: float array [N,L,4096] of T5 encoder tokens.
attention_mask: optional 0/1 array [N,L]; defaults to all tokens valid.
Unknown instructions require the configured T5 encoder. Dynamic planner output
therefore needs T5 unless every resulting exact instruction has been precomputed.

Verification performed without robot connections, external API calls or new
model downloads: both downloaded controller artifacts load with strict EMA
state dicts and produce finite synthetic CPU action arrays of [32,10] and
[32,20], using injected base/vision inputs. Focused tests additionally check
contract/adapter identity, path relocation, distinct normalization statistics,
RDT slot masks, image blacking, horizon handling and precomputed token alignment.
Complete RDT+SigLIP+T5+DINO inference needs their local assets and dependencies;
the tests do not substitute for a real sensor/control rollout.
