"""GPU target resolution, including development-only targets.

cake-ir only ships exact targets for sm_80 and newer. Colab's free tier gives a
Tesla T4 (sm_75), and many cloud A10/RTX 30 machines are sm_86, so CAKE-V
registers those as *development* targets. The elementwise path needs no
architecture features, so they are safe for it, but latency numbers for the
report should come from a target cake-ir supports natively (sm_80/sm_89/sm_90a).
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

from cake_ir import targets as _cake_targets
from cake_ir.targets import Feature, Target, get_target

DEV_TARGETS: Dict[str, Target] = {
    "sm_75": Target("sm_75", "75", frozenset(), 1024, 32, 65536),
    "sm_86": Target(
        "sm_86",
        "86",
        frozenset({Feature.MMA_SYNC, Feature.LDMATRIX, Feature.CP_ASYNC}),
        1024,
        32,
        101376,
    ),
}

CAPABILITY_TO_TARGET: Dict[Tuple[int, int], str] = {
    (7, 5): "sm_75",
    (8, 0): "sm_80",
    (8, 6): "sm_86",
    (8, 9): "sm_89",
    (9, 0): "sm_90a",
    (10, 0): "sm_100a",
    (10, 3): "sm_103a",
    (12, 0): "sm_120a",
    (12, 1): "sm_121a",
}

# Used when no GPU is visible (code generation and CPU-only tests).
DEFAULT_TARGET = "sm_80"


def register_dev_targets() -> None:
    registry = getattr(_cake_targets, "_TARGETS", None)
    if not isinstance(registry, dict):
        raise RuntimeError("cake-ir target registry layout changed; update cakev/targets.py")
    for name, target in DEV_TARGETS.items():
        registry.setdefault(name, target)


def is_dev_target(name: str) -> bool:
    return name in DEV_TARGETS


def gpu_capability() -> Optional[Tuple[int, int]]:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    return int(major), int(minor)


def resolve_target(name: Optional[str] = None) -> Target:
    """Pick the exact target: explicit name > $CAKEV_TARGET > visible GPU > default."""
    register_dev_targets()
    requested = name or os.environ.get("CAKEV_TARGET")
    if requested and requested != "auto":
        return get_target(requested)
    capability = gpu_capability()
    if capability is None:
        return get_target(DEFAULT_TARGET)
    try:
        return get_target(CAPABILITY_TO_TARGET[capability])
    except KeyError as exc:
        raise RuntimeError(
            "no CAKE-V target for compute capability %d.%d; set CAKEV_TARGET" % capability
        ) from exc
