import hashlib
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from modalities_eval.frs.likelihood import FRSLikelihoodEvaluator, resolve_modalities
from modalities_eval.frs.pi05_loglike_evaluate import history_indices, normalize_quantile, select_records


def test_history_never_crosses_episode_start_and_keeps_current_frame():
    np.testing.assert_array_equal(history_indices(4, 4, 3), [0, 0, 1, 4])
    np.testing.assert_array_equal(history_indices(20, 4, 3), [11, 14, 17, 20])


def test_quantile_normalization_preserves_out_of_range_values():
    stats = {"q01": [1.0, -2.0], "q99": [3.0, 2.0]}
    actual = normalize_quantile([[0.0, -2.0], [2.0, 4.0]], stats)
    np.testing.assert_allclose(actual, [[-2.0, -1.0], [0.0, 2.0]], atol=2e-6)
    assert actual.dtype == np.float32
    with pytest.raises(ValueError, match="dimension"):
        normalize_quantile([[1.0]], stats)


def test_record_reconstruction_checks_full_training_identity_before_sampling(tmp_path):
    # Seed 42 chooses episode 1 as validation for two episodes.
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/episodes.jsonl").write_text(
        '{"episode_index": 0, "length": 10}\n{"episode_index": 1, "length": 12}\n'
    )
    record_bytes = b"0:0:train\n3:0:train\n10:1:val\n13:1:val\n16:1:val\n"
    source_digest = hashlib.sha256(record_bytes).hexdigest()
    digest = hashlib.sha256(f"owner/data:{source_digest}\n".encode()).hexdigest()
    metadata = {"extra_metadata": {
        "cache_records_sha256": digest,
        "cache_configuration": {"sources": [{"name": "owner/data", "configuration": {
            "max_episodes": None, "max_samples": None, "val_fraction": .5,
            "split_seed": 42, "drop_tail_action_chunks": 1, "action_horizon": 4, "frame_stride": 3,
        }}]},
    }}
    rows, _ = select_records(tmp_path, metadata, max_samples=2)
    assert [row["dataset_index"] for row in rows] == [10, 16]
    assert [row["frame_index"] for row in rows] == [0, 6]
    assert [row["cache_index"] for row in rows] == [2, 4]
    metadata["extra_metadata"]["cache_records_sha256"] = "wrong"
    with pytest.raises(ValueError, match="record"):
        select_records(tmp_path, metadata)


def test_pi05_two_token_flow_likelihood_and_residual_rejection():
    from deploy_pi05.frs_inference.decoder import DecoderConfig, TactileConditionedFlowDecoder

    config = DecoderConfig(action_dim=10, action_horizon=2, tactile_window=2,
                           model_dim=8, depth=1, num_heads=2, gru_hidden_dim=8,
                           resnet_embedding_dim=3, num_tactile_tokens=2,
                           state_conditioning=True, state_dim=7)
    model = TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(7))
    engine = FRSLikelihoodEvaluator(model, num_steps=3, hutchinson_samples=1)
    full, ablated = jax.device_get(engine.evaluate(
        jnp.zeros((1, 2, 10)), jnp.ones((1, 2, 2, 3)), jnp.ones((1, 7)),
        sample_ids=jnp.array([13], dtype=jnp.uint32)))
    assert np.isfinite(full.log_likelihood).all()
    assert set(ablated) == {"tactile", "state"}
    supported, skipped = resolve_modalities(config, ["vision", "tactile", "state", "language_prompt"])
    assert supported == ("tactile", "state")
    assert set(skipped) == {"vision", "language_prompt"}
    residual_model = SimpleNamespace(config=SimpleNamespace(output_mode="learned_residual_gate"))
    with pytest.raises(ValueError, match="flow"):
        FRSLikelihoodEvaluator(residual_model)


def test_deployment_flow_velocity_matches_training_model():
    from deploy_pi05.frs_inference.decoder import DecoderConfig, TactileConditionedFlowDecoder
    from train_pi05_frs.utils.model import DecoderConfig as TrainConfig
    from train_pi05_frs.utils.model import TactileConditionedFlowDecoder as TrainModel

    import dataclasses

    cfg = DecoderConfig(action_dim=10, action_horizon=2, tactile_window=2,
                        model_dim=8, depth=1, num_heads=2, gru_hidden_dim=8,
                        resnet_embedding_dim=3, num_tactile_tokens=2,
                        state_conditioning=True, state_dim=7)
    deploy = TactileConditionedFlowDecoder(cfg, rngs=nnx.Rngs(7))
    train = TrainModel(TrainConfig(**dataclasses.asdict(cfg)), rngs=nnx.Rngs(7))
    x = jnp.arange(20, dtype=jnp.float32).reshape(1, 2, 10) / 20
    tactile = jnp.ones((1, 2, 2, 3))
    state = jnp.arange(7, dtype=jnp.float32)[None]
    np.testing.assert_allclose(deploy(x, jnp.array([.3]), tactile, state=state),
                               train(x, jnp.array([.3]), tactile, state=state), atol=1e-6)
