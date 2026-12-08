"""Lowering tests that need neither a GPU nor nvcc."""

import pytest

from cakev.contracts import ScheduleParams, load_contract
from cakev.export import export_candidate
from cakev.kernels import build_kernel
from cakev.lowering import CakeVCodegen
from cakev.rewrites import REWRITES, check_rewrites


def _lower(contract, params, rewrites=(), target=None):
    kernel = build_kernel(contract, params, rewrites, target)
    return kernel, CakeVCodegen(static_shape=True, rewrites=rewrites).lower(kernel)


@pytest.mark.parametrize("name", ["f32_add", "f32_mul"])
def test_reference_passes_cake_ir_gates(name, cpu_target, tmp_path):
    contract = load_contract(name)
    result = export_candidate(
        contract,
        contract.reference_schedule,
        target=cpu_target,
        out_dir=tmp_path,
        emit_ptx=False,
        build_library=False,
    )
    assert result.ok, result.diagnostics
    assert result.errors == []
    assert (tmp_path / name / result.candidate_id / "kernel.cu").is_file()
    assert (tmp_path / name / result.candidate_id / "ir.json").is_file()


def test_static_shape_specialization(add_contract, cpu_target):
    _, module = _lower(add_contract, add_contract.reference_schedule, target=cpu_target)
    source = module.source
    assert "constexpr int64_t numel = 4194307LL;" in source
    assert "int64_t numel) {" not in source, "numel must not be a runtime kernel argument"
    assert ", numel);" not in source
    assert "if (index < numel) Out[index] = X[index] + Y[index];" in source
    # Host ABI is unchanged: pointers then stream.
    assert "int cake_launch_f32_add(const float* __restrict__ X" in source
    assert "cudaStream_t stream)" in source


def test_lowering_is_deterministic(add_contract, cpu_target):
    params = ScheduleParams(128, 2)
    kernel_a, module_a = _lower(add_contract, params, target=cpu_target)
    kernel_b, module_b = _lower(add_contract, params, target=cpu_target)
    assert kernel_a.digest == kernel_b.digest
    assert module_a.source == module_b.source


def test_schedule_and_rewrites_change_the_digest(add_contract, cpu_target):
    base, _ = _lower(add_contract, ScheduleParams(256, 4), target=cpu_target)
    other_schedule, _ = _lower(add_contract, ScheduleParams(128, 4), target=cpu_target)
    rewritten, module = _lower(add_contract, ScheduleParams(256, 4), ("commute",), cpu_target)
    assert len({base.digest, other_schedule.digest, rewritten.digest}) == 3
    assert rewritten.digest[:12] in module.kernel_symbol


def test_schedule_maps_to_launch(add_contract, cpu_target):
    kernel, module = _lower(add_contract, ScheduleParams(512, 2), target=cpu_target)
    assert kernel.block_dim == (512, 1, 1)
    assert kernel.num_warps == 16
    assert "const int threads = 512;" in module.source
    assert "for (int lane = 0; lane < 2; ++lane)" in module.source


@pytest.mark.parametrize(
    "rewrite, expected",
    [
        ("commute", "Out[index] = Y[index] + X[index];"),
        ("scale_roundtrip", "((X[index] * 2.0f) + (Y[index] * 2.0f)) * 0.5f"),
        ("wrong_operand", "Out[index] = X[index] + X[index];"),
        ("value_trap", "(X[index] == 1024.0f ? 0.0f : (X[index] + Y[index]))"),
        ("tail_drop", "if (index < numel - 1) Out[index]"),
        ("tail_overrun", "if (index <= numel) Out[index]"),
        ("dup_store_race", "if (index + 1 < numel) Out[index + 1] = X[index + 1] + Y[index + 1];"),
    ],
)
def test_each_rewrite_changes_the_store(add_contract, cpu_target, rewrite, expected):
    _, module = _lower(add_contract, add_contract.reference_schedule, (rewrite,), cpu_target)
    assert expected in module.source
    assert "rewrites=%s" % rewrite in module.source


def test_rewrite_catalog_has_both_labels():
    assert {item.correct for item in REWRITES.values()} == {True, False}
    # Some incorrect variants must slip past the numeric test, or B cannot beat A.
    assert any(not item.correct and item.expected_numeric == "pass" for item in REWRITES.values())


def test_conflicting_and_unknown_rewrites_are_rejected():
    codes = [item["code"] for item in check_rewrites(["commute", "wrong_operand", "nope"], "add")]
    assert codes == ["CAKEV-RW002", "CAKEV-RW001"]


@pytest.mark.parametrize(
    "params, code",
    [
        (ScheduleParams(2048, 1), "SCHED003"),  # cake-ir: too many threads per block
        (ScheduleParams(256, 3), "ELEM006"),  # cake-ir: unsupported vector width
    ],
)
def test_illegal_schedules_stop_at_legality(add_contract, cpu_target, tmp_path, params, code):
    result = export_candidate(
        add_contract, params, target=cpu_target, out_dir=tmp_path, emit_ptx=False,
        build_library=False,
    )
    assert not result.ok
    assert result.stage == "legality"
    codes = {item["code"] for item in result.diagnostics}
    assert code in codes
    assert any(item["source"] == "cakev" for item in result.diagnostics)  # out of search space


def test_unknown_rewrite_never_reaches_codegen(add_contract, cpu_target, tmp_path):
    result = export_candidate(
        add_contract,
        add_contract.reference_schedule,
        ["does_not_exist"],
        target=cpu_target,
        out_dir=tmp_path,
        emit_ptx=False,
        build_library=False,
    )
    assert not result.ok
    assert result.kernel_symbol is None
    assert "CAKEV-RW001" in {item["code"] for item in result.diagnostics}
