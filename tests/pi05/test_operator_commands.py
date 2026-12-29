"""用伪终端、管道和模拟桥接验证常开解除，不连接设备。"""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import pty
import select
import shlex
import termios
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from deploy.pi05.frs_protocol import FRSChunkEnd, FRSChunkStart, FRSSteerAck, FRSSteerRequest
from deploy.pi05.frs_runtime import FRSChunkReady, FRSDiagnostics, FRSSteerResult
from deploy.pi05.operator_commands import OperatorCommands
from deploy.pi05.pi05_client import run_legacy_loop
from deploy.pi05.remote_client import _run_frs


class OperatorCommandsTest(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(StringIO()))

    def terminal(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.enterContext(patch("sys.stdin", self.enterContext(os.fdopen(slave))))
        return master, slave

    def test_disabled_does_not_read_or_print(self):
        commands = OperatorCommands(keep_gripper_open=False)
        with patch("sys.stdin") as stdin, commands.listen():
            self.assertIsNone(commands.poll())
            self.assertFalse(stdin.mock_calls)
        self.assertEqual(self.output.getvalue(), "")

    def test_one_key_and_restore_terminal_on_interrupt(self):
        master, slave = self.terminal()
        attrs = termios.tcgetattr(slave)
        commands = OperatorCommands(keep_gripper_open=True)
        with self.assertRaises(KeyboardInterrupt), commands.listen():
            self.assertIn("[G]", self.output.getvalue())
            self.assertTrue(termios.tcgetattr(slave)[3] & termios.ISIG)
            for key, expected in ((b"x", True), (b"G", False), (b"g", False)):
                os.write(master, key)
                self.assertTrue(select.select([slave], [], [], 1)[0])
                commands.poll()
                self.assertIs(commands.keep_gripper_open, expected)
            raise KeyboardInterrupt
        self.assertEqual(termios.tcgetattr(slave), attrs)
        self.assertEqual(self.output.getvalue().count("常开已解除"), 1)

    def test_headless_release_is_session_local_and_survives_stdin_eof(self):
        with open(os.devnull) as stream, patch("sys.stdin", stream):
            commands = OperatorCommands(keep_gripper_open=True)
            with commands.listen():
                commands.poll()
                self.assertTrue(commands.keep_gripper_open)
                command, path = shlex.split(self.output.getvalue().splitlines()[-1])
                self.assertEqual(command, "touch")
                marker = Path(path)
                marker.touch()
                commands.poll()
                self.assertFalse(commands.keep_gripper_open)
            self.assertFalse(marker.exists())
            new_session = OperatorCommands(keep_gripper_open=True)
            with new_session.listen():
                new_session.poll()
                self.assertTrue(new_session.keep_gripper_open)

    def test_independent_keys_allow_right_first_and_global_release(self):
        master, slave = self.terminal()
        commands = OperatorCommands(keep_gripper_open=True, independent_grippers=True)
        with commands.listen():
            for key in ("[L]", "[R]", "[G]"):
                self.assertIn(key, self.output.getvalue())
            for key, held in ((b"R", {"left"}), (b"r", {"left"}), (b"G", set())):
                os.write(master, key)
                self.assertTrue(select.select([slave], [], [], 1)[0])
                commands.poll()
                self.assertEqual(commands.held_grippers, held)

    def test_headless_independent_markers_release_each_side_once(self):
        commands = OperatorCommands(keep_gripper_open=True, independent_grippers=True)
        with patch("sys.stdin", None), commands.listen():
            files = [Path(shlex.split(line)[1]) for line in self.output.getvalue().splitlines()
                     if line.startswith("touch ")]
            markers = {path.name: path for path in files}
            self.assertEqual(set(markers), {"release-left", "release-right", "release"})
            markers["release-left"].touch()
            commands.poll()
            commands.poll()
            self.assertEqual(commands.held_grippers, {"right"})
            markers["release-right"].touch()
            commands.poll()
            self.assertFalse(commands.keep_gripper_open)
        self.assertFalse(any(path.exists() for path in files))

    def test_single_release_mode_ignores_side_keys(self):
        master, slave = self.terminal()
        commands = OperatorCommands(keep_gripper_open=True)
        with commands.listen():
            self.assertNotIn("[L]", self.output.getvalue())
            os.write(master, b"lr")
            self.assertTrue(select.select([slave], [], [], 1)[0])
            commands.poll()
            self.assertEqual(commands.held_grippers, {"left", "right"})

    def test_tilt_and_release_share_one_reader_and_stop_takes_priority(self):
        master, slave = self.terminal()
        commands = OperatorCommands(keep_gripper_open=True, manual_tilt=True)
        with commands.listen():
            for keys, expected in ((b"gt\n", "t"), (b"t\nq\n", "q")):
                os.write(master, keys)
                self.assertTrue(select.select([slave], [], [], 1)[0])
                self.assertEqual(commands.poll(), expected)
                self.assertFalse(commands.keep_gripper_open)

    def test_tilt_alone_preserves_line_input_and_has_no_gripper_prompt(self):
        master, slave = self.terminal()
        attrs = termios.tcgetattr(slave)
        commands = OperatorCommands(keep_gripper_open=False, manual_tilt=True)
        with commands.listen():
            self.assertEqual(termios.tcgetattr(slave), attrs)
            os.write(master, b"t\n")
            self.assertTrue(select.select([slave], [], [], 1)[0])
            self.assertEqual(commands.poll(), "t")
            self.assertEqual(self.output.getvalue(), "")

    def test_release_before_next_send_including_frs_retry(self):
        observation = {"observation.state": np.zeros(20, np.float32)}
        prediction = np.full((50, 20), 0.075, np.float32)
        policy = Mock(config=SimpleNamespace(state_dim=20, action_dim=20, robot_action_dim=20, action_horizon=50))
        policy.predict_action_chunk.return_value = prediction[None]
        options = dict(task="pick", image_keys=(), observation_timeout_s=1., seed=0, sample_steps=10, saver=None)
        read_fd, write_fd = os.pipe()
        self.addCleanup(os.close, write_fd)
        self.enterContext(patch("sys.stdin", self.enterContext(os.fdopen(read_fd))))
        bridge = Mock()
        bridge.receive_observation.return_value = (1, observation)

        def unnormalize(_):
            if policy.unnormalize_actions.call_count == 2:
                os.write(write_fd, b"g\n")
            return prediction

        policy.unnormalize_actions.side_effect = unnormalize
        commands = OperatorCommands(keep_gripper_open=True)
        with commands.listen():
            run_legacy_loop(bridge, policy, max_iterations=3, commands=commands, **options)
        first, second, third = [call.args[0] for call in bridge.send_action.call_args_list]
        np.testing.assert_array_equal(first[:, [9, 19]], np.float32(0.1208))
        np.testing.assert_array_equal(second, prediction)
        np.testing.assert_array_equal(third, prediction)

        def messages():
            yield FRSChunkStart(1, 1, observation, 0., 0.1, 50, "block", None, None)
            for index, key in ((0, None), (1, b"L"), (0, None), (2, b"l"), (3, b"R"), (1, None)):
                if key is not None:
                    os.write(write_fd, key + b"\n")
                yield FRSSteerRequest(1, index, index, None, False, observation)
                yield FRSSteerAck(1, index, index, "scheduled", 0.)
            yield FRSChunkEnd(1, "exhausted", 4, 0)

        bridge.receive_frs_message.side_effect = messages()
        frs = Mock(policy=policy)
        frs.begin_chunk.return_value = FRSChunkReady(1, prediction, prediction, prediction, 0., 1.)
        frs.steer_action.side_effect = lambda chunk, req, frame, i: FRSSteerResult(
            chunk, req, i, prediction, prediction, prediction, prediction[i], prediction[i],
            1, FRSDiagnostics(0., 0., 0.), 0., 1., 1., 2.,
        )
        commands = OperatorCommands(keep_gripper_open=True, independent_grippers=True)
        with commands.listen():
            _run_frs(bridge, frs, max_chunks=1, action_ack_timeout_s=1., commands=commands, **options)
        calls = bridge.send_frs_steer_action.call_args_list
        only_right_open = prediction.copy()
        only_right_open[:, 19] = 0.1208
        expected_actions = (first[0], only_right_open[1], first[0], only_right_open[2], second[3], only_right_open[1])
        for call, expected in zip(calls, expected_actions, strict=True):
            np.testing.assert_array_equal(call.args[3], expected)
            np.testing.assert_array_equal(call.kwargs["trace"]["selected_action"], expected)
