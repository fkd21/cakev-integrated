"""The numerical baseline (cakev.gpu): PTX parameter parsing, and launches on the local GPU."""

from __future__ import annotations

import ctypes
import dataclasses

import pytest
import schedules
from conftest import requires_toolchain

from cakev_verify.cakeir import build
from cakev_verify.gpu import GpuStatus, numerical_test, ptx_param_types


def _has_gpu() -> bool:
    try:
        return ctypes.CDLL("libcuda.so.1").cuInit(0) == 0
    except OSError:
        return False


requires_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs a CUDA GPU (libcuda.so.1)")


def add_oracle(host):
    return {"Out": host["X"].astype("f8") + host["Y"].astype("f8")}


def test_ptx_param_types():
    ptx = ".visible .entry k(\n\t.param .u64 k_param_0,\n\t.param .f32 k_param_1\n)\n{\n}\n"
    assert ptx_param_types(ptx, "k") == ["u64", "f32"]


@pytest.fixture(scope="module")
def reference_1000(work_dir):
    return build(schedules.add_256x4, {"N": 1000}, work_dir / "gpu_ref_1000")


@requires_toolchain
@requires_gpu
@pytest.mark.parametrize(
    ("entry", "status"),
    [
        ("add_ok", GpuStatus.PASS),
        ("add_wrong_op", GpuStatus.FAIL),
        # The overrun lands in allocation padding: a plain numerical test cannot see it.
        ("add_off_by_one", GpuStatus.PASS),
    ],
)
def test_numerical(reference_1000, add_variants_ptx, entry, status):
    spec = dataclasses.replace(reference_1000, ptx=add_variants_ptx, entry=entry)
    assert numerical_test(spec, add_oracle).status is status


@requires_toolchain
@requires_gpu
def test_memcheck_catches_overrun(reference_1000, add_variants_ptx):
    spec = dataclasses.replace(reference_1000, ptx=add_variants_ptx, entry="add_off_by_one")
    assert numerical_test(spec, add_oracle, sanitizer="memcheck").status is GpuStatus.SANITIZER
