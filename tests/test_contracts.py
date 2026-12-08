import json

import pytest

from cakev.contracts import (
    CONTRACT_DIR,
    ScheduleParams,
    available_contracts,
    load_contract,
    validate_contract_dict,
)


def test_two_reference_kernels_ship():
    assert available_contracts() == ["f32_add", "f32_mul"]


@pytest.mark.parametrize("name", ["f32_add", "f32_mul"])
def test_contract_files_are_valid(name):
    raw = json.loads((CONTRACT_DIR / (name + ".json")).read_text(encoding="utf-8"))
    assert validate_contract_dict(raw) == []
    contract = load_contract(name)
    assert contract.inputs == ("X", "Y")
    assert contract.output == "Out"
    assert contract.check_schedule(contract.reference_schedule) == []
    # Round trip keeps the file's content.
    assert contract.to_dict()["numel"] == raw["numel"]


@pytest.mark.parametrize("name", ["f32_add", "f32_mul"])
def test_numel_leaves_a_partial_last_cta(name):
    contract = load_contract(name)
    launch = contract.launch_config(contract.reference_schedule)
    assert 0 < launch["last_cta_elements"] < launch["cta_tile"], "tail handling must be exercised"


def test_launch_config_arithmetic(add_contract):
    launch = add_contract.launch_config(ScheduleParams(256, 4))
    assert launch["cta_tile"] == 1024
    assert launch["num_ctas"] == 4097
    assert launch["last_cta_elements"] == 3
    assert launch["block"] == [256, 1, 1]


def test_schedule_outside_space_is_rejected(add_contract):
    codes = [item["code"] for item in add_contract.check_schedule(ScheduleParams(96, 3))]
    assert codes == ["CAKEV-SCHED001", "CAKEV-SCHED002"]


def test_aligned_reference_keeps_cta_tile(add_contract):
    for threads in add_contract.schedule_space["threads"]:
        for width in add_contract.schedule_space["vector_width"]:
            params = ScheduleParams(threads, width)
            reference = add_contract.aligned_reference_schedule(params)
            assert reference.cta_tile == params.cta_tile
            assert reference.threads <= 1024
            assert add_contract.ctas_to_check(params) == [0, params.grid(add_contract.numel) - 1]


def test_verifier_annotations(add_contract):
    annotations = add_contract.verifier_annotations(ScheduleParams(128, 2))
    assert annotations["block_dim"] == [128, 1, 1]
    assert annotations["inputs"] == ["X", "Y"]
    assert annotations["outputs"] == ["Out"]
    assert [item["ptx_param_index"] for item in annotations["ptx_parameters"]] == [0, 1, 2]
    assert annotations["semantics"] == "real"


def test_invalid_contract_reports_errors():
    raw = json.loads((CONTRACT_DIR / "f32_add.json").read_text(encoding="utf-8"))
    raw["arguments"][2]["role"] = "input"
    raw["abi"]["launcher"] = "wrong"
    errors = validate_contract_dict(raw)
    assert any("output" in item for item in errors)
    assert any("launcher" in item for item in errors)
