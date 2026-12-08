from __future__ import annotations

import ctypes
import math
import statistics
from pathlib import Path

import torch
from cake_ir import Kernel, LaunchError, RuntimeKernel
from cake_ir.cache import CompiledArtifact

from .types import StageResult, Status
from .workloads import Workload

# cake-ir requires the target to match the GPU architecture exactly.
TARGETS = {
    (8, 0): "sm_80",
    (8, 9): "sm_89",
    (9, 0): "sm_90a",
    (10, 0): "sm_100a",
    (10, 3): "sm_103a",
    (12, 0): "sm_120a",
    (12, 1): "sm_121a",
}
# Each timing sample spans at least this long, far above the ~1 us CUDA event resolution.
MIN_SAMPLE_US = 1000.0


def device_target() -> str:
    return TARGETS[torch.cuda.get_device_capability()]


def cuda_error_text(artifact: CompiledArtifact, code: int) -> str:
    # cake-ir reports only the numeric CUDA error code. The kernel library links cudart
    # dynamically (pipeline.CUDA_FLAGS), so its handle also resolves the cudart error functions.
    library = artifact.load()
    for function in (library.cudaGetErrorName, library.cudaGetErrorString):
        function.argtypes = [ctypes.c_int]
        function.restype = ctypes.c_char_p
    return "%s (%s)" % (library.cudaGetErrorName(code).decode(), library.cudaGetErrorString(code).decode())


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


class TorchGpuEvaluator:
    # Interim implementation for end-to-end arm A runs; replace it in the registry once the
    # GPU execution module is available.
    def __init__(self, samples_per_round: int = 20, seed: int = 0) -> None:
        self.samples_per_round = samples_per_round
        self.seed = seed

    def check(
        self, kernel: Kernel, artifact: CompiledArtifact, workload: Workload, out_dir: Path
    ) -> StageResult:
        runtime = RuntimeKernel(kernel, artifact)
        inputs = workload.make_inputs(torch.Generator(device="cuda").manual_seed(self.seed))
        # Fill the output with NaN so any element the kernel does not write fails the comparison.
        output = workload.make_output().fill_(float("nan"))
        try:
            runtime.launch({**inputs, workload.output_name: output}, workload.dimensions)
            torch.cuda.synchronize()
        except LaunchError as error:
            message = "%s: %s" % (error, cuda_error_text(artifact, error.error_code))
            return StageResult("numeric", Status.FAILED, [{"code": "LAUNCH", "message": message}])
        passed, metrics, message = workload.compare(output, workload.expected(inputs))
        if passed:
            return StageResult("numeric", Status.PASSED, metrics=metrics)
        diagnostic = {"code": "NUMERIC_MISMATCH", "message": message}
        return StageResult("numeric", Status.FAILED, [diagnostic], metrics=metrics)

    def time(
        self, programs: dict[str, tuple[Kernel, CompiledArtifact]], workload: Workload, rounds: int
    ) -> dict:
        # Launches cycle through enough buffer sets to exceed twice the L2 cache, so each launch
        # reads from DRAM instead of a warm L2. Each sample times a batch of launches long enough
        # to sit far above the CUDA event resolution.
        l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
        buffer_sets = math.ceil(2 * l2_bytes / workload.bytes_per_launch) + 1
        generator = torch.Generator(device="cuda").manual_seed(self.seed)
        sets = [
            {**workload.make_inputs(generator), workload.output_name: workload.make_output()}
            for _ in range(buffer_sets)
        ]
        runtimes = {name: RuntimeKernel(kernel, artifact) for name, (kernel, artifact) in programs.items()}

        def batch(runtime: RuntimeKernel, launches: int) -> float:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for index in range(launches):
                runtime.launch(sets[index % buffer_sets], workload.dimensions)
            end.record()
            end.synchronize()
            return start.elapsed_time(end) * 1000.0 / launches

        launches = {}
        for name, runtime in runtimes.items():
            batch(runtime, buffer_sets)
            estimate = batch(runtime, buffer_sets)
            launches[name] = buffer_sets * max(1, math.ceil(MIN_SAMPLE_US / (estimate * buffer_sets)))

        samples: dict[str, list[float]] = {name: [] for name in programs}
        round_medians: dict[str, list[float]] = {name: [] for name in programs}
        names = list(programs)
        for round_index in range(rounds):
            # Rotate the order every round so no program always runs first.
            order = names[round_index % len(names) :] + names[: round_index % len(names)]
            for name in order:
                batch(runtimes[name], launches[name])
                values = [batch(runtimes[name], launches[name]) for _ in range(self.samples_per_round)]
                samples[name] += values
                round_medians[name].append(statistics.median(values))

        result = {
            "method": {
                "timer": "cuda_event",
                "min_sample_us": MIN_SAMPLE_US,
                "buffer_sets": buffer_sets,
                "l2_cache_bytes": l2_bytes,
                "rounds": rounds,
                "samples_per_round": self.samples_per_round,
                "statistic": "median of per-launch time over all samples",
            },
            "programs": {},
        }
        for name in names:
            values = samples[name]
            medians = round_medians[name]
            result["programs"][name] = {
                "median_us": statistics.median(values),
                "p10_us": _percentile(values, 0.1),
                "p90_us": _percentile(values, 0.9),
                "std_us": statistics.pstdev(values),
                "samples": len(values),
                "launches_per_sample": launches[name],
                "round_medians_us": medians,
                "round_spread_pct": 100.0 * (max(medians) - min(medians)) / statistics.median(medians),
                "raw_samples_us": values,
            }
        return result
