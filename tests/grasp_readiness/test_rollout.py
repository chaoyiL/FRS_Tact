"""抓取就绪特征、门控与视觉和 FRS 部署循环的离线行为测试。"""

from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from deploy.pi05.deployment import DUAL_ARM_PROFILE, GRIPPER_MAX_WIDTH_M, SINGLE_RIGHT_ARM_PROFILE
from deploy.pi05.frs_protocol import FRSChunkEnd, FRSChunkStart, FRSSteerAck, FRSSteerRequest
from deploy.pi05.frs_runtime import FRSChunkReady, FRSDiagnostics, FRSSteerResult
from grasp_readiness.model import FEATURE_DIM
from grasp_readiness.rollout import CAMERA_KEYS, ReadinessGate, run_rollout


def observation(left=None, right=None):
    state = np.arange(20, dtype=np.float32) / 100
    result = {"observation.state": state}
    for side, value in (("left", left), ("right", right)):
        if value is not None:
            result[CAMERA_KEYS[side]] = np.full((3, 4, 3), value, dtype=np.uint8)
    return result


def features_for(obs):
    features = np.zeros((2, FEATURE_DIM), dtype=np.float32)
    for index, side in enumerate(("left", "right")):
        features[index, 0] = float(obs[CAMERA_KEYS[side]][0, 0, 0]) / 100
    features[:, 1] = obs["observation.state"][0]
    return features


def feature_score(side, feature):
    return float(feature[0])


def policy_for(width):
    profile = SINGLE_RIGHT_ARM_PROFILE if width == 10 else DUAL_ARM_PROFILE
    action = np.arange(3 * width, dtype=np.float32).reshape(3, width) / 1000
    action.setflags(write=False)
    policy = Mock(config=SimpleNamespace(
        state_action_profile=profile,
        state_dim=7 if width == 10 else 20,
        action_horizon=3,
        action_dim=width,
        robot_action_dim=width,
    ), robot_image_keys=tuple(CAMERA_KEYS.values()))
    policy.predict_action_chunk.return_value = action[None, ...]
    policy.predict_action_chunk_with_readiness.side_effect = (
        lambda obs, task, **kwargs: (action[None, ...], features_for(obs))
    )
    policy.extract_readiness_features.side_effect = lambda obs, task: features_for(obs)
    policy.unnormalize_actions.return_value = action
    return policy, action


def fake_frs(policy, action):
    frs = Mock(policy=policy)
    frs.begin_chunk.side_effect = lambda chunk, *_args, **_kwargs: FRSChunkReady(
        chunk, action, action, action, 0.0, 1.0,
    )
    frs.steer_action.side_effect = lambda chunk, request, _frame, index: FRSSteerResult(
        chunk, request, index, action, action, action[index], action[index], action[index],
        1, FRSDiagnostics(0.0, 0.0, 0.0), 0.0, 1.0, 1.0, 2.0,
    )
    return frs


def start(chunk, obs):
    return FRSChunkStart(chunk, chunk, obs, 0.0, 0.1, 3, "block", None, None)


def request(chunk, req, index, obs):
    return FRSSteerRequest(chunk, req, index, None, False, obs)


def ack(chunk, req, index):
    return FRSSteerAck(chunk, req, index, "scheduled", 0.0)


class FakeBridge:
    def __init__(self, *, observations=(), messages=()):
        self.observations = deque(observations)
        self.messages = deque(messages)
        self.actions = []
        self.ready = []
        self.steer_actions = []

    def receive_observation(self, timeout=None):
        return self.observations.popleft()

    def receive_frs_message(self, timeout=None):
        return self.messages.popleft()

    def send_action(self, action, obs_seq, *, trace):
        assert trace["kind"] == "pi05_vision"
        self.actions.append((obs_seq, action.copy()))

    def send_frs_chunk_ready(self, obs_seq, chunk_id, trace):
        self.ready.append((obs_seq, chunk_id, trace))

    def send_frs_steer_action(self, chunk_id, request_id, action_index, action, *, trace):
        self.steer_actions.append((chunk_id, request_id, action_index, action.copy(), trace))


OPTIONS = dict(
    task="pick", image_keys=tuple(CAMERA_KEYS.values()), observation_timeout_s=1.0,
    action_ack_timeout_s=2.0, seed=7, sample_steps=5, saver=None,
)


class ReadinessGateTest(unittest.TestCase):
    def test_sides_accumulate_independently_and_release_permanently(self):
        score = Mock(side_effect=feature_score)
        gate = ReadinessGate(sides=("left", "right"), score=score, threshold=0.8, consecutive=2)
        gate.warmup(features_for(observation(90, 90)))
        self.assertEqual(gate.held_grippers, {"left", "right"})
        score.reset_mock()
        with self.assertLogs("grasp_readiness.rollout", level="INFO") as logs:
            first = gate.observe(features_for(observation(80, 70)))
            self.assertAlmostEqual(first["left"], .8)
            self.assertAlmostEqual(first["right"], .7)
            gate.observe(features_for(observation(85, 81)))
            self.assertEqual(gate.held_grippers, {"right"})
            gate.observe(features_for(observation(10, 10)))
            gate.observe(features_for(observation(10, 80)))
            gate.observe(features_for(observation(10, 85)))
            self.assertEqual(gate.observe(features_for(observation(10, 85))), {})
        self.assertEqual([call.args[0] for call in score.call_args_list],
                         ["left", "right", "left", "right", "right", "right", "right"])
        self.assertEqual(gate.held_grippers, set())
        self.assertIn("released side=left", "\n".join(logs.output))
        self.assertIn("released side=right", "\n".join(logs.output))

    def test_bad_features_and_scores_do_not_partially_update_state(self):
        score = Mock(side_effect=feature_score)
        gate = ReadinessGate(sides=("left", "right"), score=score, threshold=0.8, consecutive=2)
        valid = features_for(observation(90, 90))
        gate.observe(valid)
        for bad in (valid[0], valid.astype(np.float64), np.full_like(valid, np.nan)):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaisesRegex(ValueError, "features"):
                gate.observe(bad)
        self.assertEqual(score.call_count, 2)
        score.side_effect = lambda side, feature: float("nan") if side == "right" else 0.9
        with self.assertRaisesRegex(ValueError, "right.*score"):
            gate.observe(valid)
        self.assertEqual(gate.held_grippers, {"left", "right"})
        score.side_effect = feature_score
        gate.observe(valid)
        self.assertEqual(gate.held_grippers, set())

    def test_invalid_probabilities_and_configuration_fail_explicitly(self):
        for result in (float("nan"), float("inf"), -0.01, 1.01, True, "0.9"):
            with self.subTest(result=result):
                gate = ReadinessGate(sides=("right",), score=lambda *_: result,
                                     threshold=0.8, consecutive=1)
                with self.assertRaisesRegex(ValueError, "right.*score"):
                    gate.observe(features_for(observation(90, 90)))
                self.assertEqual(gate.held_grippers, {"right"})
        for kwargs in (
            {"sides": ()}, {"sides": ("left", "left")}, {"sides": ("middle",)},
            {"threshold": 0}, {"threshold": 1}, {"threshold": float("nan")},
            {"consecutive": 0}, {"consecutive": True}, {"consecutive": 1.5},
        ):
            values = dict(sides=("right",), score=feature_score, threshold=0.8, consecutive=1)
            values.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ReadinessGate(**values)


class RolloutTest(unittest.TestCase):
    def test_vision_reuses_action_forward_and_deduplicates_old_sequences(self):
        policy, action = policy_for(20)
        raw = action.copy()
        gate_score = Mock(side_effect=feature_score)
        gate = ReadinessGate(sides=("left", "right"), score=gate_score, threshold=0.8, consecutive=2)
        frames = [
            (1, observation(90, 10)), (1, observation(90, 90)), (0, observation(90, 90)),
            (2, observation(10, 90)), (3, observation(90, 90)), (4, observation(90, 90)),
        ]
        bridge = FakeBridge(observations=frames)
        saver = Mock()
        run_rollout(bridge, policy, frs=None, gate=gate, max_iterations=6, **{**OPTIONS, "saver": saver})
        self.assertEqual([seq for seq, _ in bridge.actions], [1, 1, 0, 2, 3, 4])
        for i, (_, sent) in enumerate(bridge.actions):
            expected = raw.copy()
            if i < 5:
                expected[:, 9] = GRIPPER_MAX_WIDTH_M
            if i < 4:
                expected[:, 19] = GRIPPER_MAX_WIDTH_M
            np.testing.assert_array_equal(sent, expected)
        np.testing.assert_array_equal(action, raw)
        self.assertEqual([call.args[0] for call in gate_score.call_args_list],
                         ["left", "right", "left", "right", "left", "right", "left"])
        self.assertEqual(gate.held_grippers, set())
        self.assertEqual(saver.submit.call_count, 6)
        self.assertEqual(policy.predict_action_chunk_with_readiness.call_count, 6)
        policy.predict_action_chunk.assert_not_called()
        policy.extract_readiness_features.assert_not_called()
        for call in policy.predict_action_chunk_with_readiness.call_args_list:
            self.assertEqual(call.kwargs, {"seed": 7, "num_steps": 5})

    def test_single_arm_profile_is_rejected_before_receiving(self):
        policy, _ = policy_for(10)
        gate = ReadinessGate(sides=("right",), score=feature_score, threshold=0.8, consecutive=1)
        bridge = Mock()
        with self.assertRaisesRegex(ValueError, "dual-arm"):
            run_rollout(bridge, policy, frs=None, gate=gate, max_iterations=1, **OPTIONS)
        bridge.receive_observation.assert_not_called()

    def test_frs_uses_each_new_request_observation_and_reuses_retry_action(self):
        policy, action = policy_for(20)
        raw = action.copy()
        score = Mock(side_effect=feature_score)
        gate = ReadinessGate(sides=("left", "right"), score=score, threshold=0.8, consecutive=2)
        messages = [
            start(1, observation(10, 10)),
            request(1, 7, 0, observation(90, 10)), ack(1, 7, 0),
            request(1, 7, 0, observation(10, 10)), ack(1, 7, 0),
            request(1, 8, 1, observation(90, 90)), ack(1, 8, 1),
            request(1, 7, 0, observation(10, 10)), ack(1, 7, 0),
            FRSChunkEnd(1, "exhausted", 2, 0),
            start(2, observation(10, 10)),
            request(2, 7, 2, observation(10, 90)), ack(2, 7, 2),
            FRSChunkEnd(2, "exhausted", 1, 0),
        ]
        bridge = FakeBridge(messages=messages)
        frs = fake_frs(policy, action)
        run_rollout(bridge, policy, frs=frs, gate=gate, max_iterations=2, **OPTIONS)
        self.assertEqual([call.args[0] for call in score.call_args_list],
                         ["left", "right", "left", "right", "right"])
        self.assertEqual(policy.extract_readiness_features.call_count, 3)
        pairs = [(call.args[0][CAMERA_KEYS["left"]][0, 0, 0],
                  call.args[0][CAMERA_KEYS["right"]][0, 0, 0])
                 for call in policy.extract_readiness_features.call_args_list]
        self.assertEqual(pairs, [(90, 10), (90, 90), (10, 90)])
        self.assertTrue(all(call.args[1] == "pick" for call in policy.extract_readiness_features.call_args_list))
        self.assertEqual(gate.held_grippers, set())
        self.assertEqual(len(bridge.ready), 2)
        first = raw[0].copy()
        first[[9, 19]] = GRIPPER_MAX_WIDTH_M
        third = raw[1].copy()
        third[19] = GRIPPER_MAX_WIDTH_M
        for sent, wanted in zip(bridge.steer_actions, (first, first, third, first, raw[2]), strict=True):
            np.testing.assert_array_equal(sent[3], wanted)
            np.testing.assert_array_equal(sent[4]["selected_action"], wanted)
        np.testing.assert_array_equal(action, raw)
        self.assertEqual(frs.begin_chunk.call_count, 2)
        self.assertEqual(frs.end_chunk.call_count, 2)

    def test_frs_invalid_protocol_messages_do_not_score(self):
        policy, action = policy_for(20)
        for messages, error, count in (
            ([start(1, observation(90, 90)), request(2, 0, 0, observation(90, 90))],
             "active chunk", 0),
            ([start(1, observation(90, 90)), request(1, 0, 0, observation(90, 90)),
              request(1, 1, 1, observation(90, 90))], "expected FRSSteerAck", 2),
        ):
            with self.subTest(error=error):
                score = Mock(side_effect=feature_score)
                gate = ReadinessGate(sides=("left", "right"), score=score,
                                     threshold=0.8, consecutive=3)
                with self.assertRaisesRegex(RuntimeError, error):
                    run_rollout(FakeBridge(messages=messages), policy, frs=fake_frs(policy, action),
                                gate=gate, max_iterations=1, **OPTIONS)
                self.assertEqual(score.call_count, count)
                self.assertEqual(gate.held_grippers, {"left", "right"})


if __name__ == "__main__":
    unittest.main()
