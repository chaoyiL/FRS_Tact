"""π0.5 客户端的会话控制。仅在 START 后监听操作员输入。"""

from __future__ import annotations

import io
import os
import select
import shlex
import sys
import tempfile
import termios
import tty
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path


class OperatorCommands:
    """在发送前非阻塞读取输入。夹爪与右臂各自解锁，只对当前会话生效。"""

    def __init__(
        self, *, keep_gripper_open: bool, single_right_arm: bool = False, manual_tilt: bool = False
    ) -> None:
        sides = ("right",) if single_right_arm else ("left", "right")
        self.held_grippers = frozenset(sides) if keep_gripper_open else frozenset()
        self.hold_right_arm = keep_gripper_open
        self.manual_tilt = manual_tilt
        self._fd: int | None = None
        self._single_key = False
        self._release_files: dict[bytes, Path] = {}
        self._line = bytearray()

    @property
    def keep_gripper_open(self) -> bool:
        return bool(self.held_grippers)

    @contextmanager
    def listen(self) -> Iterator[None]:
        """共享一个终端输入源，退出或中断时恢复原终端属性。"""
        if not self.keep_gripper_open and not self.hold_right_arm and not self.manual_tilt:
            yield
            return
        with ExitStack() as cleanup:
            if sys.stdin is not None and not sys.stdin.closed:
                try:
                    self._fd = sys.stdin.fileno()
                except io.UnsupportedOperation:
                    self._fd = None
            if self.keep_gripper_open or self.hold_right_arm:
                left = "允许左爪闭合" if "left" in self.held_grippers else "左爪未参与控制"
                keys = f"[L] {left}  [M] 允许右臂移动  [R] 允许右爪闭合"
                if self._fd is not None and os.isatty(self._fd):
                    attrs = termios.tcgetattr(self._fd)
                    cleanup.callback(termios.tcsetattr, self._fd, termios.TCSAFLUSH, attrs)
                    tty.setcbreak(self._fd)
                    self._single_key = True
                    hint = f"按 {keys}，无需回车"
                else:
                    directory = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="pi05-gripper-"))
                    self._release_files = {
                        b"l": Path(directory) / "release-left",
                        b"m": Path(directory) / "release-motion",
                        b"r": Path(directory) / "release-right",
                    }
                    hint = f"在客户端主机执行下方命令（依次对应 {keys}）"
                    if self._fd is not None:
                        hint += "，或通过标准输入发送一行 l、m 或 r"
                print(f"[gripper] 受控夹爪常开，右臂锁定 | {hint}", flush=True)
                for path in self._release_files.values():
                    print(f"touch {shlex.quote(str(path))}", flush=True)
            yield

    def poll(self) -> str | None:
        """更新夹爪权限，返回本步右臂保持指令或纯视觉倾转命令。"""
        if not self.keep_gripper_open and not self.hold_right_arm and not self.manual_tilt:
            return None
        keys = {key for key, path in self._release_files.items() if path.exists()}
        command = None
        if self._fd is not None and select.select([self._fd], [], [], 0)[0]:
            data = os.read(self._fd, 256)
            if not data:
                self._fd = None
                if self.manual_tilt:
                    return "q"
            for key in data.lower():
                if self._single_key and key in b"lmr":
                    keys.add(bytes([key]))
                elif key in b"\r\n":
                    line = bytes(self._line.strip())
                    self._line.clear()
                    if self.manual_tilt and line == b"q":
                        return "q"
                    if self.manual_tilt and line == b"t":
                        command = "t"
                    keys.add(line)
                elif self.manual_tilt or not self._single_key:
                    self._line.append(key)
        previous = self.held_grippers
        if b"l" in keys:
            self.held_grippers -= {"left"}
        if b"m" in keys and self.hold_right_arm:
            self.hold_right_arm = False
            if command is None:
                command = "hold_and_replan"
            print("[gripper] 已收到 M，右臂将从下一次规划开始恢复移动。", flush=True)
        if b"r" in keys:
            self.held_grippers -= {"right"}
        if previous != self.held_grippers:
            if "right" in self.held_grippers:
                message = "左爪恢复策略控制，右爪仍常开 [R]"
            elif "left" in self.held_grippers:
                message = "右爪恢复策略控制，左爪仍常开 [L]"
            else:
                message = "常开已解除，所有受控夹爪恢复策略控制"
            if self.hold_right_arm:
                message += "，右臂仍锁定 [M]"
            print(f"[gripper] {message}。", flush=True)
        return command if command is not None else ("hold" if self.hold_right_arm else None)
