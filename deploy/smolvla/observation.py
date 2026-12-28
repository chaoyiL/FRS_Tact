"""Model image names for the fixed bimanual server observation contract."""


def image_rename_map(state_action_profile: str) -> dict[str, str]:
    if state_action_profile == "single-right-arm-7x10":
        return {}
    if state_action_profile == "dual-arm-20x20":
        return {
            "observation.images.camera0": "observation.images.camera1",
            "observation.images.camera1": "observation.images.camera2",
        }
    raise ValueError(f"unsupported state/action profile: {state_action_profile!r}")
