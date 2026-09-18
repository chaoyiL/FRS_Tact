"""Encode only frames required by sampled action windows and episode baselines."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from train_pi05_frs.tools.train_frs import load_config, validate_config, resolved_dataset_sources, source_cache_dir


def required_frames(current_frames, episode_indices, episode_starts, *, window: int, history_stride: int):
    current = np.asarray(current_frames, dtype=np.int64)
    episodes = np.asarray(episode_indices, dtype=np.int64)
    starts = np.asarray(episode_starts, dtype=np.int64)
    if window <= 0 or history_stride <= 0 or current.shape != episodes.shape:
        raise ValueError("invalid tactile history selection")
    if np.any(current < starts[episodes]):
        raise ValueError("action sample precedes its episode")
    offsets = np.arange(window - 1, -1, -1, dtype=np.int64) * history_stride
    windows = np.maximum(current[:, None] - offsets, starts[episodes, None])
    return np.unique(np.concatenate((windows.ravel(), starts[np.unique(episodes)])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config, check_paths=True)
    import jax
    import jax.numpy as jnp
    from torch.utils.data import DataLoader, Subset
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.tactile_cache import create_tactile_cache_metadata, atomic_write_json, tactile_cache_dir
    from train_encoder.utils.checkpoint import load_tactile_encoder
    from train_encoder.utils.model import encode_resnet18
    from train_pi05_frs.pi05_cache.cache import MultiCachedPairs
    from train_pi05_frs.tools.precompute_tactile_embeddings import _TactileFrameDataset, _start_cpu_only_workers

    model, training, settings = config['model'], config['frs_training'], config['tactile_embedding_cache']
    sources = resolved_dataset_sources(config['datasets'])
    bundle = load_tactile_encoder(Path(model['tactile_encoder_path']))
    params = bundle.params['tactile_resnet']
    dimension = model['tactile_embedding_dim']

    @jax.jit
    def encode(images):
        values, _ = encode_resnet18(params, images, train=False, embedding_dim=dimension)
        return values

    for source in sources:
        repo_id = source['repo_id']
        meta = LeRobotDatasetMetadata(repo_id=repo_id, root=Path(source['root']), revision=source.get('revision'))
        pairs = MultiCachedPairs([source_cache_dir(config['action_cache']['root'], repo_id)], source_names=[repo_id])
        all_indices = np.arange(len(pairs))
        starts = np.array([meta.episodes[i]['dataset_from_index'] for i in range(meta.total_episodes)])
        frames = required_frames(pairs.metadata_values(all_indices, 'dataset_index'),
                                 pairs.metadata_values(all_indices, 'episode_index'), starts,
                                 window=model['action_horizon'] // training['tactile_window_divisor'],
                                 history_stride=training['history_stride'])
        output = tactile_cache_dir(settings['root'], repo_id)
        output.mkdir(parents=True, exist_ok=True)
        dtype = np.dtype(settings['dtype'])
        expected = create_tactile_cache_metadata(repo_id=repo_id, revision=meta.revision, dataset_root=meta.root,
            total_frames=meta.total_frames, tactile_keys=model['tactile_keys'], source_tactile_keys=model['tactile_keys'],
            embedding_dim=dimension, image_size=model['tactile_image_size'], dtype=dtype,
            encoder_path=Path(model['tactile_encoder_path']))
        expected.update(coverage='sampled_action_context', required_frames=len(frames),
                        action_cache_records_sha256=pairs.manifest['records_sha256'],
                        tactile_window=model['action_horizon'] // training['tactile_window_divisor'],
                        history_stride=training['history_stride'])
        metadata_path = output / 'metadata.json'
        completed = 0
        if metadata_path.exists():
            import json
            existing = json.loads(metadata_path.read_text())
            for key in set(expected) - {'status', 'completed_frames'}:
                if expected[key] != existing.get(key):
                    raise ValueError(f'sampled tactile cache mismatch: {key}')
            np.testing.assert_array_equal(np.load(output / 'computed_frame_indices.npy'), frames)
            completed = existing['completed_frames']
            assert 0 <= completed <= len(frames)
            embeddings = np.load(output / 'embeddings.npy', mmap_mode='r+')
            assert embeddings.shape == (meta.total_frames, len(model['tactile_keys']), dimension)
            if existing['status'] == 'complete':
                assert completed == len(frames)
                print(f'already complete: {repo_id} {completed} required frames', flush=True)
                continue
        else:
            embeddings = np.lib.format.open_memmap(output / 'embeddings.npy', mode='w+', dtype=dtype,
                            shape=(meta.total_frames, len(model['tactile_keys']), dimension))
            embeddings[:] = np.nan  # Unrequested frames must never silently act as real features.
            embeddings.flush()
            np.save(output / 'computed_frame_indices.npy', frames)
            atomic_write_json(metadata_path, expected)
        dataset = LeRobotDataset(repo_id=repo_id, root=meta.root, revision=meta.revision,
                                 visual_keys=model['tactile_keys'], return_uint8=True)
        selected = Subset(_TactileFrameDataset(dataset, tactile_keys=model['tactile_keys'],
                                             image_size=model['tactile_image_size']), frames[completed:].tolist())
        workers = settings['precompute_num_workers']
        options = dict(dataset=selected, batch_size=settings['precompute_batch_size'], shuffle=False,
                       num_workers=workers, persistent_workers=workers > 0)
        if workers:
            options.update(prefetch_factor=settings['precompute_prefetch_factor'], multiprocessing_context='spawn')
        iterator = _start_cpu_only_workers(DataLoader(**options), workers)
        started = time.monotonic()
        print(f'{repo_id}: encoding {len(frames)} required history/baseline frames out of {meta.total_frames}', flush=True)
        for batch_number, (frame_indices, images) in enumerate(iterator, 1):
            indices = np.asarray(frame_indices, dtype=np.int64)
            np.testing.assert_array_equal(indices, frames[completed:completed + len(indices)])
            image_array = np.asarray(images.numpy(), dtype=np.uint8)
            flat = image_array.reshape((-1,) + image_array.shape[2:])
            encoded = np.asarray(jax.device_get(encode(jnp.asarray(flat, dtype=jnp.float32) / 255.)))
            assert np.isfinite(encoded).all()
            embeddings[indices] = encoded.reshape(len(indices), len(model['tactile_keys']), dimension).astype(dtype)
            completed += len(indices)
            if batch_number % settings['precompute_flush_every'] == 0 or completed == len(frames):
                embeddings.flush()
                atomic_write_json(metadata_path, {**expected, 'completed_frames': completed,
                                  'status': 'complete' if completed == len(frames) else 'incomplete'})
                print(f'{repo_id}: {completed}/{len(frames)} required frames; elapsed={time.monotonic()-started:.1f}s', flush=True)
        assert completed == len(frames)


if __name__ == '__main__':
    main()
