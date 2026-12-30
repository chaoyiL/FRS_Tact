"""在部署终端用 c / n 保存同帧双腕 RGB、20 维状态和左腕人工就绪标签。"""

from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import select
import sys
import termios
import threading
import time
import tty

import cv2
import numpy as np

from . import CAMERA_KEYS


class LeftCapture:
    """控制循环只更新最近一帧。读键和存盘都在独立线程完成。"""

    def __init__(self, root: Path, mode: str):
        self.mode = mode
        self.folder = root / f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        self._latest = None

    def update(self, observation, **source: int) -> None:
        # 桥接器每帧独立解包，策略另取副本。一次替换图像及其来源，避免跨帧配错。
        self._latest = (observation, time.time_ns(), source)

    @contextmanager
    def listen(self):
        """仅在交互终端接管单键，保留 Ctrl+C 的中断语义。"""
        if sys.stdin is None or sys.stdin.closed or not sys.stdin.isatty():
            print("[capture] 当前输入不是交互终端，未启用 c / n 键采集。", flush=True)
            yield
            return
        fd = sys.stdin.fileno()
        original = termios.tcgetattr(fd)
        stop = threading.Event()
        worker = threading.Thread(target=self._listen, args=(fd, stop), name="left-wrist-capture")
        try:
            tty.setcbreak(fd)
            worker.start()
            print(f"[capture] 左腕标注 [C] 应闭合（正） [N] 暂不应闭合（负）"
                  f"。无需回车，不控制夹爪。目录 {self.folder}", flush=True)
            yield
        finally:
            stop.set()
            try:
                if worker.is_alive():
                    worker.join()
            finally:
                termios.tcsetattr(fd, termios.TCSAFLUSH, original)

    def _listen(self, fd, stop):
        index = 0
        while True:
            try:
                if not select.select([fd], [], [], 0 if stop.is_set() else .025)[0]:
                    if stop.is_set():
                        return
                    continue
                keys = os.read(fd, 256)
            except OSError as error:
                print(f"[capture] 终端读取失败，结束采集 {error}", flush=True)
                return
            if not keys:
                return
            labels = [1 if key == ord("c") else 0 for key in keys.lower() if key in b"cn"]
            if not labels:
                continue
            frame = self._latest
            pressed_ns = time.time_ns()
            # 刚 START 时没有部署帧，保留按键并等首帧，不能用预热画面代替。
            while frame is None:
                if stop.wait(.005):
                    print("[capture] 会话结束前未收到部署图像，无法保存。", flush=True)
                    return
                frame = self._latest
            observation, received_ns, source = frame
            left, right = (observation.get(key) for key in CAMERA_KEYS.values())
            state = np.asarray(observation.get("observation.state"), dtype=np.float32)
            if (state.shape != (20,) or not np.isfinite(state).all()
                    or any(not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                           or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size for rgb in (left, right))):
                print("[capture] 缺少有效双腕 RGB 或 20 维状态，未写入样本。", flush=True)
                continue
            for label in labels:
                index += 1
                kind = "positive" if label else "negative"
                path = self.folder / f"left_{kind}_{index:06d}.png"
                right_path = self.folder / f"right_{index:06d}.png"
                state_path = self.folder / f"state_{index:06d}.npy"
                record = dict(index=index, image=path.name, right_image=right_path.name, state=state_path.name,
                              side="left", label=label, mode=self.mode,
                              received_ns=received_ns, pressed_ns=pressed_ns, **source)
                try:
                    self.folder.mkdir(parents=True, exist_ok=True)
                    for image_path, rgb in ((path, left), (right_path, right)):
                        if not cv2.imwrite(str(image_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                            raise OSError(f"写入失败 {image_path}")
                    np.save(state_path, state)
                    with (self.folder / "labels.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record) + "\n")
                except (OSError, cv2.error) as error:
                    print(f"[capture] 第 {index} 张标注保存失败 {error}", flush=True)
                    continue
                age_ms = (pressed_ns - received_ns) / 1e6
                timing = f"收帧距按键 {age_ms:.0f} ms" if age_ms >= 0 else f"等待首帧 {-age_ms:.0f} ms"
                status = "左手应闭合" if label else "左手暂不应闭合"
                print(f"[capture] {status} +1  {path.name}  {timing}", flush=True)
