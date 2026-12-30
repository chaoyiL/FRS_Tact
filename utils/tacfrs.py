"""π0.5 单任务 TacFRS 的训练、权重和部署契约。TR-07-gate 为 TR-07-residual 的对照组。"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


METHODS = {
    "TR-07-residual": "aligned_residual_flow",
    "TR-07-gate": "aligned_composite",
}
TR_VARIANTS = frozenset({"full", "action_init", "direct_residual", "state_only", "random_action_cond"})


class ArmLayout:
    """单任务和共享训练共用的原生 VLA 布局。单臂使用右腕，双臂左腕在前。"""

    def __init__(self, num_arms: int) -> None:
        self.num_arms = num_arms
        self._validate_num_arms()

    def _validate_num_arms(self) -> None:
        if type(self.num_arms) is not int or self.num_arms not in (1, 2):
            raise ValueError("num_arms 必须为 1 或 2")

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


def checkpoint_extra(extra: Mapping[str, Any]) -> Mapping[str, Any]:
    """仅在读取旧快照时，根据明确的训练目标区分两版曾共用的名称。"""
    if extra.get("tr_version") != "TR-07":
        return extra
    loss = extra.get("loss_mode")
    if loss in (METHODS["TR-07-residual"], "aligned_direct_residual"):
        version = "TR-07-residual"
    elif loss in (METHODS["TR-07-gate"], "aligned_direct_composite"):
        version = "TR-07-gate"
    else:
        return extra
    result = {**extra, "tr_version": version}
    config = extra.get("training_configuration")
    if isinstance(config, Mapping) and config.get("tr_version") == "TR-07":
        result["training_configuration"] = {**config, "tr_version": version}
    return result


@dataclass(frozen=True)
class TRSpec(ArmLayout):
    """每腕物理动作按位置 3、旋转 6、夹爪 1 排列。双臂的左腕在前。"""

    tr_version: str
    num_arms: int
    output_dim_per_arm: int
    tr_variant: str = "full"

    def __post_init__(self) -> None:
        if not isinstance(self.tr_version, str) or self.tr_version not in METHODS:
            raise ValueError(f"未知的 TacFRS 版本 {self.tr_version!r}")
        if not isinstance(self.tr_variant, str) or self.tr_variant not in TR_VARIANTS:
            raise ValueError(f"未知的 TacFRS 变体 {self.tr_variant!r}")
        self._validate_num_arms()
        if type(self.output_dim_per_arm) is not int or self.output_dim_per_arm not in (9, 10):
            raise ValueError("output_dim_per_arm 必须为 9 或 10")

    @classmethod
    def from_config(cls, section: Mapping[str, Any]) -> "TRSpec":
        return cls(
            section.get("tr_version"), section.get("num_arms"),
            section.get("output_dim_per_arm"), section.get("tr_variant", "full"),
        )

    @property
    def action_dim(self) -> int:
        return self.num_arms * self.output_dim_per_arm

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(arm * 10 + i for arm in range(self.num_arms) for i in range(self.output_dim_per_arm))

    @property
    def aligned(self) -> bool:
        """单任务模型按当前执行行对齐观测，共享模型使用独立策略。"""
        return self.tr_version in METHODS

    @property
    def predicts_delta(self) -> bool:
        """TR-07-residual 的流和直接回归头都预测 GT − VLA。"""
        return self.tr_version == "TR-07-residual"

    @property
    def uses_tactile_gate(self) -> bool:
        return self.tr_version == "TR-07-gate"

    @property
    def uses_reverse(self) -> bool:
        return self.tr_variant not in ("action_init", "direct_residual", "random_action_cond")

    @property
    def uses_flow(self) -> bool:
        return self.tr_variant != "direct_residual"

    @property
    def uses_tactile(self) -> bool:
        return self.tr_variant != "state_only"

    @property
    def uses_plan_condition(self) -> bool:
        return self.tr_variant == "random_action_cond"

    @property
    def output_target(self) -> str:
        return "residual" if self.predicts_delta else "action"

    @property
    def output_mode(self) -> str:
        return "flow" if self.uses_flow else "direct_residual"

    @property
    def condition_mode(self) -> str:
        return "state_only" if not self.uses_tactile else ("tactile_state_plan" if self.uses_plan_condition else "tactile_state")

    @property
    def supports_low_gate_bypass(self) -> bool:
        return self.uses_tactile_gate and self.uses_tactile and self.num_arms == 1

    @property
    def metadata(self) -> dict[str, Any]:
        loss_mode = METHODS[self.tr_version]
        if self.tr_variant == "direct_residual":
            loss_mode = "aligned_direct_residual" if self.predicts_delta else "aligned_direct_composite"
        return {
            "tr_version": self.tr_version,
            "num_arms": self.num_arms,
            "output_dim_per_arm": self.output_dim_per_arm,
            "loss_mode": loss_mode,
            "tr_variant": self.tr_variant,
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
        extra = checkpoint_extra(extra)
        for key, value in self.metadata.items():
            actual = extra.get(key, "full" if key == "tr_variant" else None)
            if type(actual) is not type(value) or actual != value:
                raise ValueError(f"TacFRS checkpoint {key} 不匹配，期望 {value!r}，实际 {actual!r}")
        if "output_target" in extra and extra["output_target"] != self.output_target:
            raise ValueError(f"TacFRS checkpoint output_target 不匹配，期望 {self.output_target!r}")
        expected = {
            "output_mode": self.output_mode,
            "condition_mode": self.condition_mode,
            "action_dim": self.action_dim,
            "num_tactile_tokens": self.num_arms * 2,
            "state_conditioning": True,
            "state_dim": self.state_dim,
            "tactile_token_identity": False,
        }
        for key, value in expected.items():
            if decoder.get(key, "tactile_state" if key == "condition_mode" else None) != value:
                raise ValueError(f"TacFRS decoder_config.{key} 不匹配，期望 {value!r}")
