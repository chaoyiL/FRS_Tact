"""π0.5 单任务 TacFRS 的训练、权重和部署契约。此模块不导入 JAX。"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


METHODS = {
    "TR-04": "composite_nearest",
    "TR-06": "learned_residual",
    "TR-07": "aligned_residual_flow",
}
ABLATIONS = {"TR-01": "gt_flow", "TR-02": "vla_flow"}


@dataclass(frozen=True)
class TRSpec:
    """每腕物理动作按位置 3、旋转 6、夹爪 1 排列。双臂的左腕在前。"""

    tr_version: str
    num_arms: int
    output_dim_per_arm: int

    def __post_init__(self) -> None:
        if not isinstance(self.tr_version, str) or self.tr_version not in METHODS | ABLATIONS:
            raise ValueError(f"未知的 TacFRS 版本 {self.tr_version!r}")
        if type(self.num_arms) is not int or self.num_arms not in (1, 2):
            raise ValueError("num_arms 必须为 1 或 2")
        if type(self.output_dim_per_arm) is not int or self.output_dim_per_arm not in (9, 10):
            raise ValueError("output_dim_per_arm 必须为 9 或 10")

    @classmethod
    def from_config(cls, section: Mapping[str, Any], *, allow_ablation: bool = False) -> "TRSpec":
        spec = cls(section.get("tr_version"), section.get("num_arms"), section.get("output_dim_per_arm"))
        if spec.tr_version in ABLATIONS and not allow_ablation:
            raise ValueError(f"{spec.tr_version} 仅供消融实验使用")
        return spec

    @property
    def action_dim(self) -> int:
        return self.num_arms * self.output_dim_per_arm

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(arm * 10 + i for arm in range(self.num_arms) for i in range(self.output_dim_per_arm))

    @property
    def residual(self) -> bool:
        """TR-06 的直接残差与门控头，跳过反演。"""
        return self.tr_version == "TR-06"

    @property
    def aligned(self) -> bool:
        """TR-07 从反演结果解码残差，按当前执行行对齐观测。"""
        return self.tr_version == "TR-07"

    @property
    def supports_low_gate_bypass(self) -> bool:
        return self.tr_version == "TR-04" and self.num_arms == 1

    @property
    def state_dim(self) -> int:
        return 7 if self.num_arms == 1 else 20

    @property
    def profile(self) -> str:
        return "single-right-arm-7x10" if self.num_arms == 1 else "dual-arm-20x20"

    def model_config(self, model: Mapping[str, Any]) -> dict[str, Any]:
        """按机械臂补齐 VLA 输入输出。保留显式参数供调用方校验，包括双臂 32 维填充。"""
        return {
            "state_action_profile": self.profile,
            "state_dim": self.state_dim,
            "robot_action_dim": 10 * self.num_arms,
            "action_dim": 10 * self.num_arms,
            "action_horizon": 50,
            "camera_map": {
                f"{side}_wrist_0_rgb": f"observation.images.camera{i}"
                for i, side in enumerate(("left", "right")) if self.num_arms == 2 or i == 1
            },
            **model,
        }

    @property
    def tactile_keys(self) -> tuple[str, ...]:
        return tuple(
            f"observation.images.tactile_{side}_{arm}"
            for arm in range(2 - self.num_arms, 2)
            for side in ("left", "right")
        )

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "tr_version": self.tr_version,
            "num_arms": self.num_arms,
            "output_dim_per_arm": self.output_dim_per_arm,
            "loss_mode": (METHODS | ABLATIONS)[self.tr_version],
            "steered_action_dim": self.action_dim,
            "action_indices": list(self.indices),
            "gripper_policy": "vla" if self.output_dim_per_arm == 9 else "tr",
        }

    def validate_checkpoint(self, metadata: Mapping[str, Any]) -> None:
        """只接受对应训练目标、紧凑通道顺序和解码器结构的 checkpoint。"""
        extra = metadata.get("extra_metadata")
        decoder = metadata.get("decoder_config")
        if not isinstance(extra, Mapping) or not isinstance(decoder, Mapping):
            raise ValueError("TacFRS checkpoint 缺少 extra_metadata 或 decoder_config")
        for key, value in self.metadata.items():
            if type(extra.get(key)) is not type(value) or extra[key] != value:
                raise ValueError(f"TacFRS checkpoint {key} 不匹配，期望 {value!r}，实际 {extra.get(key)!r}")
        expected = {
            "output_mode": "learned_residual_gate" if self.residual else "flow",
            "action_dim": self.action_dim,
            "num_tactile_tokens": self.num_arms * 2,
            "state_conditioning": True,
            "state_dim": self.state_dim,
            "tactile_token_identity": False,
        }
        for key, value in expected.items():
            if decoder.get(key) != value:
                raise ValueError(f"TacFRS decoder_config.{key} 不匹配，期望 {value!r}")
