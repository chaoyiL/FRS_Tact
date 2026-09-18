import json
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from train_pi05_frs.tools.precompute_sampled_tactile_embeddings import required_frames
_spec = importlib.util.spec_from_file_location(
    'pi05_sampled_tactile_cache', Path(__file__).resolve().parents[1] / 'src/lerobot/datasets/tactile_cache.py')
tactile_cache = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tactile_cache)


def test_sampled_history_keeps_original_time_spacing_and_episode_baseline():
    frames = required_frames([0, 10, 110], [0, 0, 1], [0, 100], window=3, history_stride=3)
    np.testing.assert_array_equal(frames, [0, 4, 7, 10, 100, 104, 107, 110])
    frames = required_frames([101], [1], [0, 100], window=3, history_stride=3)
    np.testing.assert_array_equal(frames, [100, 101])  # Never read history from a different episode.


@pytest.mark.parametrize('sampled', [False, True])
def test_cached_reader_rejects_frames_outside_sampled_coverage(tmp_path, monkeypatch, sampled):
    monkeypatch.setattr(tactile_cache, 'tactile_encoder_fingerprint', lambda path: 'encoder')
    metadata = tactile_cache.create_tactile_cache_metadata(
        repo_id='example/press', revision='v3.0', dataset_root=tmp_path, total_frames=5,
        tactile_keys=['touch'], source_tactile_keys=['touch'], embedding_dim=2, image_size=224,
        dtype='float16', encoder_path=tmp_path, completed_frames=5, status='complete')
    if sampled:
        metadata.update(coverage='sampled_action_context', completed_frames=2)
        np.save(tmp_path / 'computed_frame_indices.npy', [0, 3])
    (tmp_path / 'metadata.json').write_text(json.dumps(metadata))
    np.save(tmp_path / 'embeddings.npy', np.ones((5, 1, 2), dtype=np.float16))
    reader = tactile_cache.TactileEmbeddingCache(tmp_path, repo_id='example/press', revision='v3.0',
        total_frames=5, tactile_keys=['touch'], source_tactile_keys=['touch'], embedding_dim=2,
        image_size=224, encoder_path=tmp_path)
    np.testing.assert_array_equal(reader.get_many([[0, 3]]), np.ones((1, 2, 1, 2)))
    if sampled:
        with pytest.raises(ValueError, match='not included'):
            reader.get_many([0, 1])
        with pytest.raises(ValueError, match='not included'):
            reader[1]
    else:
        np.testing.assert_array_equal(reader[1], np.ones((1, 2)))
