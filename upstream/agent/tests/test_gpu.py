import dataclasses
import json

import pytest
import torch

from cakev_agent.backends import load_backends
from cakev_agent.gpu import MIN_SAMPLE_US, TorchGpuEvaluator, device_target
from cakev_agent.pipeline import Pipeline
from cakev_agent.types import Status
from cakev_agent.workloads import WORKLOADS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

BACKENDS = {"ptx": "stub", "gpu": "torch", "equivalence": "stub"}
ADD = {"block_threads": 256, "num_warps": 8, "vector_width": 4, "alignment": 16}
CASES = [
    ("f32_add", ADD),
    ("f32_add", {**ADD, "block_threads": 128, "num_warps": 4, "vector_width": 1, "alignment": 4}),
    ("f32_relu", {**ADD, "block_threads": 1024, "num_warps": 32, "vector_width": 2, "alignment": 8}),
    ("f32_gemm", {"tile_m": 16, "tile_n": 16, "tile_k": 16}),
    ("f32_gemm", {"tile_m": 8, "tile_n": 64, "tile_k": 8}),
    ("f32_gemm", {"tile_m": 32, "tile_n": 32, "tile_k": 128}),
]


@pytest.mark.parametrize(("name", "params"), CASES)
def test_compiled_kernel_matches_reference_and_is_timed(tmp_path, name, params):
    workload = dataclasses.replace(WORKLOADS[name], target=device_target())
    pipeline = Pipeline(workload, load_backends(BACKENDS), tmp_path / "cache")
    numeric = pipeline.run(params, tmp_path / "out", reference_ptx=None).stages["numeric"]
    assert numeric.status is Status.PASSED, numeric.diagnostics
    metrics = numeric.metrics
    assert metrics["p10_us"] <= metrics["latency_us"] <= metrics["p90_us"]
    assert metrics["reference_latency_us"] > 0
    if name == "f32_gemm":
        # Correct tilings must sit well inside the tolerance, or the tolerance is too tight.
        assert metrics["max_abs_error"] < 0.1 * workload.atol

    candidate = json.loads((tmp_path / "out" / "timing.json").read_text())["programs"]["candidate"]
    assert candidate["launches_per_sample"] * candidate["median_us"] >= 0.5 * MIN_SAMPLE_US
    # Batched timing must resolve below the ~1 us CUDA event step, so samples are not all
    # copies of a few quantized values.
    assert len(set(candidate["raw_samples_us"])) > 5


def test_launch_failure_names_the_cuda_error(tmp_path):
    # A 1024-thread GEMM tile needs more registers than a block may hold on some
    # architectures (72 per thread on sm_120a); where it launches, it must be correct.
    workload = dataclasses.replace(WORKLOADS["f32_gemm"], target=device_target())
    pipeline = Pipeline(workload, load_backends(BACKENDS), tmp_path / "cache")
    numeric = pipeline.run({"tile_m": 32, "tile_n": 32, "tile_k": 32}, tmp_path / "out", None).stages["numeric"]
    if numeric.status is Status.FAILED:
        assert numeric.diagnostics[0]["code"] == "LAUNCH"
        assert "resources" in numeric.diagnostics[0]["message"]
    else:
        assert numeric.status is Status.PASSED


def test_wrong_kernel_is_reported_as_numeric_mismatch(tmp_path):
    add = dataclasses.replace(WORKLOADS["f32_add"], target=device_target())
    pipeline = Pipeline(add, load_backends(BACKENDS), tmp_path / "cache")
    kernel = add.build(add.reference)
    artifact = pipeline.compiler.compile(kernel)
    # Check the add kernel against the mul reference to simulate a candidate that computes the wrong result.
    result = TorchGpuEvaluator().check(kernel, artifact, dataclasses.replace(add, op="mul"), tmp_path)
    assert result.status is Status.FAILED
    assert result.diagnostics[0]["code"] == "NUMERIC_MISMATCH"
