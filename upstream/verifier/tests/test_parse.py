"""Unit tests for output classification and signature parsing (no Volta or nvcc needed)."""

from __future__ import annotations

import json

import pytest

from cakev_verify import Code, Status
from cakev_verify.cuda import BuildError, bind_params, parse_signature
from cakev_verify.spec import Array, ArrayKind, Param
from cakev_verify.volta import layout, parse_output


def test_equivalent():
    out = (
        "Exec: 0.019s  instructions: 23552  block syncs: 0  warp syncs: 0\n"
        "VC check: 0.005s (decision procedure 0.003s)  elements: 1024\n"
        "EQUIVALENT\n"
    )
    result = parse_output(out, "", 0)
    assert result.status is Status.EQUIVALENT and result.passed
    assert result.elements_checked == 1024


def test_not_equivalent_lists_elements():
    out = (
        "VC check: 0.005s  elements: 1024\n"
        "NOT EQUIVALENT: 12 mismatched element(s)\n"
        "  Out[0]\n  Out[1]\n  ... (10 more)\n"
    )
    result = parse_output(out, "", 1)
    assert result.status is Status.NOT_EQUIVALENT and not result.passed
    assert result.mismatch_count == 12
    assert result.mismatches == ("Out[0]", "Out[1]")


# Messages follow the Display impls in volta_analysis (eval/error.rs, driver.rs).
REF, OPT = "error: reference kernel: ", "error: optimized kernel: "


@pytest.mark.parametrize(
    ("stderr", "code", "kernel"),
    [
        (OPT + "data race on Shared[0x4]: t1 conflicts with t0", Code.DATA_RACE, "candidate"),
        (REF + "deadlock: 256 thread(s) blocked", Code.DEADLOCK, "reference"),
        (OPT + "t3: out-of-bounds Global access at 0x1 (width 4) at pc 7", Code.OUT_OF_BOUNDS, "candidate"),
        ("error: output shape mismatch: array 'Out': 1024 vs 512", Code.FOOTPRINT_MISMATCH, None),
        (REF + "lowering failed: Unsupported instruction: Ex2", Code.UNSUPPORTED_PTX, "reference"),
        (OPT + "t0: address is symbolic at pc 3; not a structured-CTA", Code.NOT_CONCRETE, "candidate"),
        ("error: something new", Code.VOLTA_ERROR, None),
    ],
)
def test_error_classification(stderr, code, kernel):
    result = parse_output("", stderr + "\n", 1)
    assert result.diagnostics[0].code is code
    assert result.diagnostics[0].kernel == kernel
    assert result.diagnostics[0].hint


def test_parse_error_without_prefix():
    result = parse_output("", "Unexpected token\n --> k.ptx:3:1\n", 1)
    assert result.status is Status.UNSUPPORTED
    assert result.diagnostics[0].code is Code.PTX_PARSE


def test_volta_that_cannot_start_is_an_error():
    stderr = "volta: error while loading shared libraries: libz3.so.4: cannot open shared object file\n"
    result = parse_output("", stderr, 127)
    assert result.status is Status.ERROR
    assert result.diagnostics[0].code is Code.VOLTA_ERROR
    assert "source scripts/env.sh" in result.diagnostics[0].message


def test_json_roundtrip():
    data = json.loads(parse_output("elements: 4\nEQUIVALENT\n", "", 0, runtime_s=0.5).to_json())
    assert data["status"] == "EQUIVALENT" and data["passed"] is True and data["runtime_s"] == 0.5


def test_parse_signature():
    source = (
        'extern "C" __global__ void k('
        "const float* __restrict__ X, float* Out, int64_t N, unsigned n2, float a) {}"
    )
    args = parse_signature(source, "k")
    assert [(a.ctype, a.name, a.pointer) for a in args] == [
        ("float", "X", True),
        ("float", "Out", True),
        ("int64_t", "N", False),
        ("unsigned", "n2", False),
        ("float", "a", False),
    ]
    arrays = [Array("X", 4, 8, ArrayKind.IN), Array("Out", 4, 8, ArrayKind.OUT)]
    params = bind_params(args, arrays, {"N": 8, "n2": 2, "a": 1})
    assert params == (
        Param("ptr", "X"),
        Param("ptr", "Out"),
        Param("int", 8),
        Param("int", 2),
        Param("float", 1),
    )
    with pytest.raises(BuildError):
        bind_params(args, arrays, {"N": 8})


def test_layout_leaves_gaps():
    arrays = [Array("A", 4, 1000, ArrayKind.IN), Array("B", 4, 1000, ArrayKind.OUT)]
    (_, a), (_, b) = layout(arrays)
    assert b - (a + 4000) >= 0x10000
