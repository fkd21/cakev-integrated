import shutil

import pytest

from cakev_agent.backends import load_backends
from cakev_agent.gpu import cuda_error_text
from cakev_agent.pipeline import Pipeline
from cakev_agent.types import Status
from cakev_agent.workloads import WORKLOADS

STUBS = {"ptx": "stub", "gpu": "stub", "equivalence": "stub"}


@pytest.fixture
def pipeline(tmp_path):
    return Pipeline(WORKLOADS["f32_add"], load_backends(STUBS), tmp_path / "cache")


@pytest.mark.parametrize("name", sorted(WORKLOADS))
def test_reference_schedule_verifies_and_lowers(name, tmp_path):
    workload = WORKLOADS[name]
    pipeline = Pipeline(workload, load_backends(STUBS), tmp_path / "cache")
    result = pipeline.run(workload.reference, tmp_path / "out", reference_ptx=None)
    assert result.stages["verify"].status is Status.PASSED
    assert result.stages["lower"].status is Status.PASSED
    assert "cake_launch_%s" % name in (tmp_path / "out" / "kernel.cu").read_text()


ADD = {"block_threads": 256, "num_warps": 8, "vector_width": 4, "alignment": 16}


@pytest.mark.parametrize(
    ("name", "params", "code"),
    [
        ("f32_add", {**ADD, "vector_width": 8}, "ELEM006"),
        ("f32_add", {**ADD, "alignment": 4}, "ELEM007"),
        ("f32_add", {**ADD, "block_threads": 2048, "num_warps": 64}, "SCHED001"),
        ("f32_gemm", {"tile_m": 64, "tile_n": 32, "tile_k": 16}, "SCHED003"),
    ],
)
def test_illegal_schedule_returns_verifier_code_and_stops(tmp_path, name, params, code):
    pipeline = Pipeline(WORKLOADS[name], load_backends(STUBS), tmp_path / "cache")
    result = pipeline.run(params, tmp_path / "out", reference_ptx=None)
    assert result.stages["verify"].status is Status.FAILED
    assert code in {item["code"] for item in result.stages["verify"].diagnostics}
    assert result.stages["lower"].status is Status.NOT_RUN
    assert not (tmp_path / "out" / "kernel.cu").exists()


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc (module load cuda)")
def test_compile_builds_shared_library_on_cpu_node(pipeline, tmp_path):
    result = pipeline.run(WORKLOADS["f32_add"].reference, tmp_path / "out", reference_ptx=None)
    assert result.stages["compile"].status is Status.PASSED
    assert list((tmp_path / "cache").rglob("*.so"))
    # ptxas resource usage is part of the agent-readable build log.
    assert "registers" in (tmp_path / "out" / "build.log").read_text()
    # Without a GPU backend the numeric stage must be not_run, never treated as passed.
    assert result.stages["numeric"].status is Status.NOT_RUN


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc (module load cuda)")
def test_gemm_tile_beyond_static_shared_memory_fails_in_nvcc_with_readable_log(tmp_path):
    # The cake-ir verifier admits this tile, but its 64 KB of static shared memory exceeds
    # the 48 KB limit, so the error reaches the agent only through nvcc and build.log.
    pipeline = Pipeline(WORKLOADS["f32_gemm"], load_backends(STUBS), tmp_path / "cache")
    result = pipeline.run({"tile_m": 32, "tile_n": 32, "tile_k": 256}, tmp_path / "out", None)
    assert result.stages["verify"].status is Status.PASSED
    assert result.stages["compile"].status is Status.FAILED
    assert "shared" in (tmp_path / "out" / "build.log").read_text()


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc (module load cuda)")
def test_launch_error_codes_are_translated_without_a_gpu(pipeline):
    artifact = pipeline.compiler.compile(WORKLOADS["f32_add"].build(WORKLOADS["f32_add"].reference))
    text = cuda_error_text(artifact, 701)
    assert text.startswith("cudaErrorLaunchOutOfResources")


def test_params_that_cake_ir_cannot_build_are_reported_as_invalid():
    gemm = WORKLOADS["f32_gemm"]
    assert "positive" in gemm.check_params({"tile_m": 4, "tile_n": 4, "tile_k": 0})
    assert "exactly these keys" in gemm.check_params({"tile_m": 4})
    assert gemm.check_params(gemm.reference) is None
