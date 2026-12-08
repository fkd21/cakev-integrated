"""Load compiled candidates for execution.

cake-ir's ``RuntimeKernel`` checks the device architecture by looking up
``cudaGetDevice`` inside the compiled shared library. With CUDA 13's nvcc the
statically linked cudart no longer exports that symbol, so the lookup fails
even though the kernel itself is fine. We run the same exact-target check
through torch and then load the library with cake-ir's check disabled.
"""

from __future__ import annotations

from typing import Any

from cake_ir import Kernel, RuntimeKernel
from cake_ir.cache import CompiledArtifact


class TargetMismatchError(RuntimeError):
    pass


def device_compute() -> str:
    import torch

    major, minor = torch.cuda.get_device_capability()
    return "%d%d" % (major, minor)


def load_runtime(kernel: Kernel, artifact: CompiledArtifact) -> Any:
    expected = "".join(ch for ch in kernel.target.compute if ch.isdigit())
    actual = device_compute()
    if actual != expected:
        raise TargetMismatchError(
            "exact target mismatch: kernel requires %s, active device is sm_%s"
            % (kernel.target.name, actual)
        )
    return RuntimeKernel(kernel, artifact, enforce_exact_target=False)
