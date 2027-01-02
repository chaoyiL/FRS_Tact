"""共享 TR-07-residual 的原生布局、有效动作归一化和对齐行监督。"""

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from flax import nnx

from train.pi05_frs.utils.joint import MaskedResidual, active_mse, pack_batch
from train.pi05_frs.utils.tr_loss import loss_components
from utils.tacfrs import TRSpec
from utils.tr_decoder import DecoderConfig, TactileConditionedFlowDecoder


def _native(arms):
    rng = np.random.default_rng(arms)
    batch = {"k": np.array([arms], dtype=np.int32)}
    for key in ("vla", "gt", "flow_base"):
        batch[key] = rng.standard_normal((1, 3, arms * 10), dtype=np.float32)
    batch["live_state"] = rng.standard_normal((1, 7 if arms == 1 else 20), dtype=np.float32)
    batch["live_tactile"] = rng.standard_normal((1, 2, arms * 2, 4), dtype=np.float32)
    return batch


def _loss(model, batch):
    parts = loss_components(
        model, batch, spec=TRSpec("TR-07-residual", 2, 10, "full"),
        training={"aux_decode_steps": 10, "aux_decode_solver": "fireflow"},
        u=jnp.linspace(0.2, 0.8, len(batch["k"])), keep=jnp.ones(len(batch["k"]), dtype=bool),
    )
    return jnp.stack([parts["row_fm"], parts["row_decode"]])


class JointResidualTest(unittest.TestCase):
    def test_four_tasks_use_aligned_full_defaults(self):
        from train.pi05_frs.tools.train_joint_frs import DEFAULT, native_config
        from train.pi05_frs.utils.objective_schema import endpoint_weight, time_alignment

        plan = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
        for name, task in plan["tasks"].items():
            with self.subTest(task=name):
                config = native_config(plan["train"], task)
                spec = TRSpec.from_config(config)
                hp = config["frs_training"]
                self.assertTrue(time_alignment(spec, hp))
                self.assertEqual(endpoint_weight(spec, hp), 1.0)

    def test_joint_epoch_preserves_sources_and_samples_exactly_once(self):
        from train.pi05_frs.tools.train_joint_frs import mixed_batches

        def load(source, ix, spec, hp, **kwargs):
            batch = {k: np.repeat(v, len(ix), axis=0) for k, v in _native(spec.num_arms).items()}
            batch["vla"][:, 0, -1] = source + ix
            yield ix, batch

        tasks = {}
        expected = []
        for index, count in enumerate((22, 31, 28, 12)):
            spec = TRSpec("TR-07-residual", 2 if index < 2 else 1, 10)
            tasks[str(index)] = (100 * index, spec, {"train": np.arange(count)})
            expected.extend(100 * index + np.arange(count))
        seen = []
        with mock.patch("train.pi05_frs.training.batches", side_effect=load):
            for ix, batch in mixed_batches(tasks, {"seed": 42, "batch_size": 4}, epoch=1):
                ids = batch["vla"][:len(ix), 0, -1]
                np.testing.assert_array_equal(ids, np.asarray(expected)[ix])
                np.testing.assert_array_equal(batch["action_mask"][:len(ix), 0], ids < 200)
                self.assertFalse(batch["action_mask"][len(ix):].any())
                seen.extend(ids)
        self.assertCountEqual(seen, expected)
        self.assertNotEqual(seen, expected)

    def test_native_layouts(self):
        single, dual = _native(1), _native(2)
        one, two = pack_batch(single, 1), pack_batch(dual, 2)
        for key, value in dual.items():
            np.testing.assert_array_equal(two[key], value)
        np.testing.assert_array_equal(two["action_mask"], np.ones((1, 20), dtype=bool))
        np.testing.assert_array_equal(one["action_mask"], np.arange(20)[None, :] >= 10)
        for key, value in single.items():
            expected = np.zeros_like(dual[key])
            if key.endswith("state"):
                expected[:, 7:14] = value
            elif key.endswith("tactile"):
                expected[:, :, 2:] = value
            elif key == "k":
                expected[:] = value
            else:
                expected[..., 10:] = value
            np.testing.assert_array_equal(one[key], expected)

    def test_equal_sample_weights_and_padded_tail(self):
        mask = jnp.array([[False] * 10 + [True] * 10, [True] * 20, [False] * 20])
        error = jnp.array([[99.] * 10 + [1.] * 10, [3.] * 20, [99.] * 20])
        self.assertEqual(float(active_mse(error, mask)), 5.0)
        block = jnp.stack([error, 2 * error], axis=1)
        self.assertEqual(float(active_mse(block, mask)), 12.5)
        grad = jax.grad(active_mse)(block, mask)
        np.testing.assert_array_equal(grad[0, :, :10], 0)
        np.testing.assert_array_equal(grad[2], 0)

    def test_masked_fireflow_and_aligned_supervision(self):
        config = DecoderConfig(
            action_dim=20, action_horizon=3, tactile_window=2, gru_hidden_dim=4,
            resnet_embedding_dim=4, model_dim=8, depth=1, num_heads=2, mlp_ratio=2,
            num_tactile_tokens=4, state_conditioning=True, state_dim=20,
        )
        model = TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(7))
        model.blocks[0].fc1.dtype = model.blocks[0].fc2.dtype = jnp.bfloat16
        dual = _native(2)
        packed = pack_batch(dual, 2)
        np.testing.assert_allclose(
            _loss(model, packed), _loss(model, dual), rtol=1e-5, atol=1e-6,
        )

        # 同批混合单双臂，空闲臂上的噪声不应影响对齐行损失。
        single = pack_batch(_native(1), 1)
        batch = {key: jnp.concatenate([single[key], packed[key]]) for key in packed}
        noisy = dict(batch)
        for key in ("flow_base", "gt", "vla"):
            noisy[key] = batch[key].at[0, :, :10].set(100 if key != "gt" else -100)
        noisy["live_tactile"] = batch["live_tactile"].at[0, :, :2].set(100)

        view = MaskedResidual(model, batch["action_mask"])
        np.testing.assert_array_equal(view.condition_mask[0], [True, False, False, True, True])

        def velocity(b):
            return view(b["flow_base"], jnp.array([0.2, 0.8]), b["live_tactile"], state=b["live_state"])

        expected = velocity(batch)
        np.testing.assert_array_equal(expected[0, :, :10], 0)
        np.testing.assert_allclose(velocity(noisy), expected)
        reference = _loss(model, batch)
        np.testing.assert_allclose(_loss(model, noisy), reference, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
