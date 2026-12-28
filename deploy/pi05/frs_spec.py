"""Select a deployment layout without changing the single-task training API."""

from collections.abc import Mapping
from typing import Any

from utils.tacfrs import TRSpec


class SharedFRSSpec(TRSpec):
    """Shared v1 corrects pose on the native arms and keeps both VLA grippers."""

    def __post_init__(self) -> None:
        if self.tr_variant != "full":
            raise ValueError("shared-v1 does not support TR variants")
        if self.tr_version != "shared-v1":
            raise ValueError("Expected shared-v1")
        if type(self.num_arms) is not int or self.num_arms not in (1, 2):
            raise ValueError("shared-v1 requires num_arms=1 or 2")
        if type(self.output_dim_per_arm) is not int or self.output_dim_per_arm != 9:
            raise ValueError("shared-v1 requires output_dim_per_arm=9 (VLA gripper)")

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "shared_frs_interface_version": 1,
            "canonical_action_order": ["left_10d", "right_10d"],
            "inactive_wrist_policy": "masked_every_ode_step_and_attention",
            "loss_mode": "bimanual_gated",
        }

    def validate_checkpoint(self, metadata: Mapping[str, Any]) -> None:
        # The decoder always has two wrists, even for a native right-arm policy.
        for section, expected in (
            ("extra_metadata", self.metadata),
            ("decoder_config", {
                "output_mode": "flow",
                "action_dim": 20,
                "num_tactile_tokens": 4,
                "state_conditioning": False,
                "tactile_token_identity": True,
            }),
        ):
            values = metadata.get(section)
            if not isinstance(values, Mapping):
                raise ValueError(f"shared FRS checkpoint is missing {section}")
            for key, value in expected.items():
                if type(values.get(key)) is not type(value) or values[key] != value:
                    raise ValueError(f"shared FRS {section}.{key} must be {value!r}")


def deployment_spec(config: Mapping[str, Any]) -> TRSpec:
    """Use the native VLA arm layout for either a shared or single-task decoder."""
    if config.get("tr_version") == "shared-v1":
        return SharedFRSSpec.from_config(config)
    return TRSpec.from_config(config)
