"""verify() on cake-ir schedules: launch derivation, build failures, contract errors."""

from __future__ import annotations

import schedules
from conftest import requires_toolchain

from cakev_verify import Code, Contract, Status, verify
from cakev_verify.cakeir import launch, symbolic_math


def test_launch_elementwise():
    assert launch(schedules.add_256x4, {"N": 1000}) == ((256, 1, 1), (1, 1, 1))
    assert launch(schedules.add_128x4, {"N": 1024}) == ((128, 1, 1), (2, 1, 1))


def test_launch_gemm():
    assert launch(schedules.simt_t16, {"M": 20, "N": 40, "K": 8}) == ((16, 16, 1), (3, 2, 1))
    assert launch(schedules.wmma_2x2, {"M": 64, "N": 32, "K": 16}) == ((128, 1, 1), (1, 2, 1))


def test_symbolic_math_rewrites_expf_only():
    source = "#include <math.h>\nfloat f(float x) { return expf(x) + myexpf(x); }\n"
    rewritten = symbolic_math(source)
    assert "__symexpf(x) + myexpf(x)" in rewritten
    assert rewritten.index("extern") > rewritten.index("#include <math.h>")
    assert symbolic_math("int x;") == "int x;"


@requires_toolchain
def test_schedule_equivalence():
    result = verify(schedules.add_256x4, schedules.add_512x2, Contract({"N": 1024}))
    assert result.status is Status.EQUIVALENT


@requires_toolchain
def test_footprint_mismatch_is_unsupported():
    result = verify(schedules.add_256x4, schedules.add_128x4, Contract({"N": 1024}))
    assert result.status is Status.UNSUPPORTED
    assert result.diagnostics[0].code is Code.FOOTPRINT_MISMATCH


@requires_toolchain
def test_rejected_schedule_is_build_error():
    result = verify(schedules.add_256x4, schedules.add_128x8, Contract({"N": 1024}))
    assert result.status is Status.ERROR
    assert result.diagnostics[0].code is Code.BUILD_FAILED
    assert result.diagnostics[0].kernel == "candidate"


@requires_toolchain
def test_signature_mismatch():
    result = verify(schedules.wmma_2x2, schedules.simt_t16, Contract({"M": 16, "N": 16, "K": 16}))
    assert result.diagnostics[0].code is Code.SIGNATURE_MISMATCH


@requires_toolchain
def test_unbound_symbol_is_build_error():
    result = verify(schedules.add_256x4, schedules.add_256x4, Contract({}))
    assert result.diagnostics[0].code is Code.BUILD_FAILED
