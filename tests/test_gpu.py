"""End-to-end tests on a real GPU: numeric outcomes, timing, and the A/B gate."""

import pytest

from cakev.agent_api import Candidate, ReplayProposer
from cakev.contracts import ScheduleParams, load_contract
from cakev.export import export_candidate
from cakev.pipeline import Pipeline, run_search
from cakev.rewrites import REWRITES
from cakev.verifier_api import LabelOracleVerifier

pytestmark = [pytest.mark.gpu, pytest.mark.nvcc]


def _runtime(result):
    from cakev.runtime import load_runtime

    return load_runtime(result.kernel_ir, result.artifact)


@pytest.mark.parametrize("name", ["f32_add", "f32_mul"])
@pytest.mark.parametrize("threads, width", [(32, 1), (256, 4), (1024, 2)])
def test_schedules_are_numerically_correct(name, threads, width, tmp_path):
    from cakev.numeric import numeric_check

    contract = load_contract(name)
    result = export_candidate(contract, ScheduleParams(threads, width), out_dir=tmp_path)
    assert result.ok, result.diagnostics
    report = numeric_check(_runtime(result), contract)
    assert report.passed, report


@pytest.mark.parametrize("rewrite", sorted(REWRITES))
def test_rewrite_numeric_outcome_matches_catalog(rewrite, tmp_path):
    """The intentionally incorrect variants behave as documented under the numeric test."""
    from cakev.numeric import numeric_check

    contract = load_contract("f32_add")
    result = export_candidate(contract, contract.reference_schedule, [rewrite], out_dir=tmp_path)
    assert result.ok, result.diagnostics
    report = numeric_check(_runtime(result), contract)
    assert ("pass" if report.passed else "fail") == REWRITES[rewrite].expected_numeric, report


def test_timing_is_positive(tmp_path):
    import torch

    from cakev.numeric import make_inputs
    from cakev.timing import benchmark

    contract = load_contract("f32_add")
    result = export_candidate(contract, contract.reference_schedule, out_dir=tmp_path)
    runtime = _runtime(result)
    tensors = make_inputs(contract)
    out = torch.empty(contract.numel, device="cuda")
    stream = torch.cuda.current_stream()
    report = benchmark(
        lambda: runtime.launch({**tensors, "Out": out}, {}, stream=stream),
        warmup=3,
        iterations=10,
        bytes_moved=contract.bytes_moved,
    )
    assert report.median_us > 0
    assert report.effective_gbps > 0


def test_gate_blocks_numerically_silent_bug(tmp_path):
    contract = load_contract("f32_add")
    candidates = [
        Candidate("f32_add", ScheduleParams(256, 4), ("tail_overrun",)),
        Candidate("f32_add", ScheduleParams(128, 4), ()),
    ]
    summaries = {}
    for config in ("A", "B"):
        pipeline = Pipeline(contract, config, LabelOracleVerifier(), out_dir=tmp_path / config)
        summaries[config] = run_search(pipeline, ReplayProposer(candidates), budget=2)
    assert summaries["A"]["incorrect_acceptances"] == 1
    assert summaries["B"]["incorrect_acceptances"] == 0
    assert summaries["B"]["accepted"] == 1
    assert summaries["B"]["best_valid_latency_us"] > 0
    # The label oracle answers instantly; exporting the aligned reference must not
    # be billed as verification time.
    assert summaries["B"]["reference_export_s"] > 0
    assert summaries["B"]["verification_gating_s"] < 0.5
