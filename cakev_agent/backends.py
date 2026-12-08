from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from cake_ir import Kernel
from cake_ir.cache import CompiledArtifact

from .gpu import TorchGpuEvaluator
from .types import StageResult
from .workloads import Workload


class PtxExporter(Protocol):
    # When passed, artifacts["ptx"] is the name of a .ptx file written in out_dir.
    # Every backend lists artifacts by file name only, and the files must live in out_dir.
    def export(self, kernel: Kernel, cuda_source: Path, out_dir: Path) -> StageResult: ...


class GpuEvaluator(Protocol):
    # Correctness of one compiled kernel against the workload's reference result.
    def check(
        self, kernel: Kernel, artifact: CompiledArtifact, workload: Workload, out_dir: Path
    ) -> StageResult: ...

    # Interleaved timing of several correct programs in fresh rounds. Returns {"method": ...,
    # "programs": {name: {"median_us", "p10_us", "p90_us", "std_us", "samples",
    # "round_medians_us", "round_spread_pct", "raw_samples_us"}}}.
    def time(
        self, programs: dict[str, tuple[Kernel, CompiledArtifact]], workload: Workload, rounds: int
    ) -> dict: ...


class EquivalenceChecker(Protocol):
    # docs/design.md §4.2 maps VOLTA outcomes to Status values.
    def check(
        self, reference_ptx: Path, candidate_ptx: Path, workload: Workload, out_dir: Path
    ) -> StageResult: ...


class StubPtxExporter:
    def export(self, kernel: Kernel, cuda_source: Path, out_dir: Path) -> StageResult:
        return StageResult.not_run("ptx", "PTX export is not connected yet")


class StubGpuEvaluator:
    def check(
        self, kernel: Kernel, artifact: CompiledArtifact, workload: Workload, out_dir: Path
    ) -> StageResult:
        return StageResult.not_run("numeric", "GPU evaluation is not connected yet")

    def time(
        self, programs: dict[str, tuple[Kernel, CompiledArtifact]], workload: Workload, rounds: int
    ) -> dict:
        # Timing only runs after check() passes, which the stub never does.
        raise RuntimeError("GPU evaluation is not connected")


class StubEquivalenceChecker:
    def check(
        self, reference_ptx: Path, candidate_ptx: Path, workload: Workload, out_dir: Path
    ) -> StageResult:
        return StageResult.not_run("equivalence", "equivalence checking is not connected yet")


@dataclass
class Backends:
    ptx: PtxExporter
    gpu: GpuEvaluator
    equivalence: EquivalenceChecker


from .real_backends import NvccPtxExporter, VoltaEquivalenceChecker

REGISTRY = {
    "ptx": {"stub": StubPtxExporter, "nvcc": NvccPtxExporter},
    "gpu": {"stub": StubGpuEvaluator, "torch": TorchGpuEvaluator},
    "equivalence": {"stub": StubEquivalenceChecker, "volta": VoltaEquivalenceChecker},
}


def load_backends(names: dict[str, str]) -> Backends:
    return Backends(**{kind: REGISTRY[kind][names[kind]]() for kind in REGISTRY})
