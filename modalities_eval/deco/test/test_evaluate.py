from __future__ import annotations

import pytest
import torch

from modalities_eval.deco.evaluate import (
    _batch_rows,
    _require_checkpoint_payload,
    _select_episode_positions,
    _select_positions,
)
from modalities_eval.deco.likelihood import LikelihoodIntegrationResult
from train_deco.model_factory import MODEL_TYPE, STAGE2_MODEL_TYPE


def _config(model_type=MODEL_TYPE):
    config = {
        "model_type": model_type,
        "source_obs_dim": 3,
        "obs_dim": 2,
        "action_dim": 2,
        "chunk_size": 4,
        "hidden_dim": 32,
        "layers": 1,
        "heads": 4,
        "image_size": 32,
        "inference_steps": 2,
        "rope_height": 32,
        "rope_width": 32,
        "camera_names": ["camera-0", "camera-1"],
        "observation_indices": [0, 2],
    }
    if model_type == STAGE2_MODEL_TYPE:
        from train_deco.lerobot_vision_dataset import TACTILE_NAMES

        config["tactile_field_order"] = list(TACTILE_NAMES)
    return config


def _payload(model_type=MODEL_TYPE):
    payload = {
        "model": {},
        "config": _config(model_type),
        "stats": {},
    }
    if model_type == STAGE2_MODEL_TYPE:
        payload.update({"stage": 2, "model_type": STAGE2_MODEL_TYPE})
    return payload


def test_checkpoint_contract_distinguishes_stage2_identity() -> None:
    config, stats = _require_checkpoint_payload(_payload())
    assert config["model_type"] == MODEL_TYPE
    assert stats == {}
    stage2 = _payload(STAGE2_MODEL_TYPE)
    _require_checkpoint_payload(stage2)
    del stage2["stage"]
    with pytest.raises(ValueError, match="top-level identity"):
        _require_checkpoint_payload(stage2)


class MetadataDataset:
    def __len__(self):
        return 12

    def sample_metadata(self, index):
        return {"full_action_horizon": index not in {0, 5, 11}}


def test_position_cap_spreads_samples_across_split() -> None:
    assert _select_positions(MetadataDataset(), start=0, stride=1, max_samples=3) == [1, 6, 10]
    assert _select_positions(MetadataDataset(), start=0, stride=2, max_samples=20) == [2, 4, 6, 8, 10]


class EpisodeMetadataDataset:
    rows = (
        {"source": "a", "episode_index": 4, "frame_index": 0, "full_action_horizon": True},
        {"source": "a", "episode_index": 4, "frame_index": 5, "full_action_horizon": True},
        {"source": "a", "episode_index": 4, "frame_index": 10, "full_action_horizon": True},
        {"source": "a", "episode_index": 4, "frame_index": 15, "full_action_horizon": False},
        {"source": "a", "episode_index": 9, "frame_index": 0, "full_action_horizon": True},
    )

    def __len__(self):
        return len(self.rows)

    def sample_metadata(self, index):
        return self.rows[index]


def test_episode_position_selection_uses_real_frames_and_complete_horizons() -> None:
    assert _select_episode_positions(
        EpisodeMetadataDataset(),
        episode_index=4,
        source_name=None,
        start_frame=5,
        frame_stride=5,
        max_samples=10,
    ) == [1, 2]


def test_batch_rows_preserve_logp_component_identity() -> None:
    full = LikelihoodIntegrationResult(
        x_base=torch.zeros(1, 1, 1),
        divergence_integral=torch.tensor([3.0]),
        log_p_base=torch.tensor([7.0]),
        log_likelihood=torch.tensor([10.0]),
    )
    removed = LikelihoodIntegrationResult(
        x_base=torch.zeros(1, 1, 1),
        divergence_integral=torch.tensor([1.0]),
        log_p_base=torch.tensor([5.0]),
        log_likelihood=torch.tensor([6.0]),
    )
    rows = _batch_rows(
        metadata=[
            {
                "dataset_position": 4,
                "source": "a",
                "episode_index": 2,
                "global_episode_index": 2,
                "frame_index": 9,
            }
        ],
        task_index=torch.tensor([1]),
        modalities=("vision",),
        full=full,
        ablated={"vision": removed},
    )
    assert rows[0]["contribution"] == pytest.approx(4.0)
    assert rows[0]["delta_log_p_base"] == pytest.approx(2.0)
    assert rows[0]["delta_divergence_integral"] == pytest.approx(2.0)
