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
    """在发送前非阻塞读取输入。解除常开只影响当前会话，不能再次切回。"""

    def __init__(
        self, *, keep_gripper_open: bool, independent_grippers: bool = False, manual_tilt: bool = False
    ) -> None:
        self.held_grippers: frozenset[str] = frozenset(("left", "right")) if keep_gripper_open else frozenset()
        self._independent = independent_grippers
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
        if not self.keep_gripper_open and not self.manual_tilt:
            yield
            return
        with ExitStack() as cleanup:
            if sys.stdin is not None and not sys.stdin.closed:
                try:
                    self._fd = sys.stdin.fileno()
                except io.UnsupportedOperation:
                    self._fd = None
            if self.keep_gripper_open:
                if self._fd is not None and os.isatty(self._fd):
                    attrs = termios.tcgetattr(self._fd)
                    cleanup.callback(termios.tcsetattr, self._fd, termios.TCSAFLUSH, attrs)
                    tty.setcbreak(self._fd)
                    self._single_key = True
                    keys = "[L] 仅左爪  [R] 仅右爪  [G] 双爪" if self._independent else "[G] 解除常开"
                    hint = f"按 {keys} 交还策略控制，无需回车"
                else:
                    directory = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="pi05-gripper-"))
                    if self._independent:
                        self._release_files[b"l"] = Path(directory) / "release-left"
                        self._release_files[b"r"] = Path(directory) / "release-right"
                    self._release_files[b"g"] = Path(directory) / "release"
                    hint = "在客户端主机执行下方命令解除常开"
                    if self._independent:
                        hint += "（release-left 左爪、release-right 右爪、release 双爪，选一条）"
                    if self._fd is not None:
                        keys = "l（左）、r（右）或 g（双爪）" if self._independent else "g"
                        hint += f"，或通过标准输入发送一行 {keys}"
                print(f"[gripper] 夹爪常开 | {hint}", flush=True)
                for path in self._release_files.values():
                    print(f"touch {shlex.quote(str(path))}", flush=True)
            yield

    def poll(self) -> str | None:
        """处理夹爪解除和倾转行命令，q 优先于 t。"""
        if not self.keep_gripper_open and not self.manual_tilt:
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
                if self._single_key and key in (b"glr" if self._independent else b"g"):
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
        if b"g" in keys:
            self.held_grippers = frozenset()
        elif self._independent:
            if b"l" in keys:
                self.held_grippers -= {"left"}
            if b"r" in keys:
                self.held_grippers -= {"right"}
        if previous != self.held_grippers:
            if "right" in self.held_grippers:
                message = "左爪恢复策略控制，右爪仍常开 [R]"
            elif "left" in self.held_grippers:
                message = "右爪恢复策略控制，左爪仍常开 [L]"
            else:
                message = "常开已解除，所有受控夹爪恢复策略控制"
            print(f"[gripper] {message}，从下一次新动作生效。", flush=True)
        return command
