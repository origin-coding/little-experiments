from typing import Literal

import torch

DevicePreference = Literal["auto", "cpu", "xpu"]


def resolve_device(
    preference: DevicePreference = "auto",
) -> torch.device:
    if preference == "auto":
        preference = "xpu" if torch.xpu.is_available() else "cpu"

    if preference == "xpu" and not torch.xpu.is_available():
        raise RuntimeError("Intel XPU was requested but is unavailable.")

    return torch.device(preference)
