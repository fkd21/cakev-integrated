"""End-to-end verdicts: cake-ir's f32_add as reference vs hand-written candidates (correct and broken)."""

from __future__ import annotations

import dataclasses

import pytest
import schedules
from conftest import requires_toolchain

from cakev_verify import Code, Status, acceptance_gate, verify_specs
from cakev_verify.cakeir import build

pytestmark = requires_toolchain


@pytest.fixture(scope="module")
def reference(work_dir):
    """cake-ir f32_add (256 threads x 4) built for each N used below."""
    return {n: build(schedules.add_256x4, {"N": n}, work_dir / f"ref_{n}") for n in (1000, 1024, 4096)}


def candidate(reference_spec, ptx, entry):
    # Same arrays, params and launch as the reference; only the kernel differs.
    return dataclasses.replace(reference_spec, label=entry, ptx=ptx, entry=entry)


@pytest.mark.parametrize(
    ("entry", "n", "status", "code"),
    [
        ("add_ok", 1024, Status.EQUIVALENT, None),
        ("add_ok", 1000, Status.EQUIVALENT, None),
        ("add_smem_sync", 1024, Status.EQUIVALENT, None),
        ("add_wrong_op", 1024, Status.NOT_EQUIVALENT, Code.MISMATCHED_ELEMENTS),
        ("add_wrong_index", 1024, Status.NOT_EQUIVALENT, Code.MISMATCHED_ELEMENTS),
        ("add_off_by_one", 1000, Status.UNSAFE, Code.OUT_OF_BOUNDS),
        ("add_no_tail_guard", 1000, Status.UNSAFE, Code.OUT_OF_BOUNDS),
        ("add_smem_race", 1024, Status.RACE, Code.DATA_RACE),
        ("add_split_barrier", 1024, Status.DEADLOCK, Code.DEADLOCK),
        # Bugs that only show on a partial last tile are invisible when N is a multiple of the tile:
        # the contract's shapes decide what is checked.
        ("add_off_by_one", 1024, Status.EQUIVALENT, None),
        ("add_no_tail_guard", 1024, Status.EQUIVALENT, None),
        # Volta executes CTA 0 only: a bug outside it is missed unless the shape makes it CTA 0.
        ("add_wrong_after_cta0", 4096, Status.EQUIVALENT, None),
        ("add_wrong_last_cta", 4096, Status.EQUIVALENT, None),
        ("add_wrong_last_cta", 1000, Status.NOT_EQUIVALENT, Code.MISMATCHED_ELEMENTS),
    ],
)
def test_verdict(reference, add_variants_ptx, entry, n, status, code):
    result = verify_specs(reference[n], candidate(reference[n], add_variants_ptx, entry), timeout=120)
    assert result.status is status, result.to_json()
    assert acceptance_gate(result) is (status is Status.EQUIVALENT)
    if code is not None:
        assert result.diagnostics[0].code is code
        assert result.diagnostics[0].kernel in (None, "candidate")


def test_mismatch_details(reference, add_variants_ptx):
    result = verify_specs(reference[1024], candidate(reference[1024], add_variants_ptx, "add_wrong_op"))
    assert result.mismatch_count == 1024
    assert result.mismatches[0] == "Out[0]"
    assert result.elements_checked == 1024
    assert result.volta_version.startswith("volta ")
