"""Upload inventory/hash/overwrite guards, using only temporary fixture ZIPs."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools import package_exec_upload as pack


def fixture(project):
    def write(name, value="fixture\n"):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    sources = {}
    for name in ("tools/audit_executable_diagnostics.py", "tools/diverse_evidence.py", "cakev/executable_diagnostics.py",
                 "cakev/diverse_repair.py", "cakev/repair_planner.py"):
        write(name)
        sources[name] = pack.sha((project / name).read_bytes())
    for name in ("pyproject.toml", "README.md", "upstream/verifier/tests/test_parse.py", "upstream/verifier/tests/kernels/example.cu",
                 "cakev/exec_repair.py", "cakev/exec_server.py", "cakev/exec_state.py", "cakev/exec_experiment.py", "tools/exec_protocol.md",
                 "tools/exec_evidence.py", "tools/exec_feedback_audit.py", "tools/preflight_exec.py", "tools/run_exec_round.py"):
        write(name)
    for name in ("results/raw.json", "cakev/build/binary.py", "tools/third_party/vendor.py", "tests/__pycache__/x.py",
                 "cakev/.hidden/file.py", "cakev/auth.json", "tests/credentials.json", "tools/credentials/settings.json", ".codex/auth.json"):
        write(name, "must not be packaged")
    write("old_delivery.zip", "old archive")
    write("old_delivery.receipt.json", "old receipt")
    checks = {k: True for k in ("real_preflight_valid", "exactly_96_nodes", "exactly_six_verified_endpoints",
        "independent_reconstruction_and_replay_match", "correct_endpoint_false_exclusions_zero",
        "terminal_filter_preserves_budget_paths", "nontrivial_terminal_shrink_observed", "all_historical_candidate_states_valid",
        "shared_planner_independent_checks_pass", "no_pipeline_or_torch_import")}
    gate = dict(profile="executable_diagnostics_development_audit", passed=True, planner_audited=True,
                nodes=96, checks=checks, analysis_source_sha256=sources)
    write("results/gate.json", json.dumps(gate))
    return project / "results/gate.json"


def test_upload_includes_current_execution_and_upstream_sources_with_exact_gate(tmp_path):
    project = tmp_path / "project"
    gate = fixture(project)
    output = tmp_path / "upload.zip"
    receipt = pack.package_upload(gate, output, project=project)
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("SOURCE_SHA256.json"))
        assert names == set(manifest) | {"SOURCE_SHA256.json"}
        assert manifest == json.loads(output.with_suffix(".manifest.json").read_text()) == receipt["source_sha256"]
        assert all(hashlib.sha256(archive.read(name)).hexdigest() == digest for name, digest in manifest.items())
        assert archive.read(pack.GATE_MEMBER) == gate.read_bytes()
        assert "integrated/upstream/verifier/tests/test_parse.py" in names
        assert "integrated/upstream/verifier/tests/kernels/example.cu" in names
        assert not any("results/" in name or "build/" in name or "third_party/" in name or "/." in name
                       or "auth.json" in name or "credentials" in name or "__pycache__" in name for name in names)
        assert not any("old_delivery" in name for name in names)
    assert receipt["sha256"] == pack.sha(output.read_bytes())
    assert receipt["offline_gate"]["sha256"] == pack.sha(gate.read_bytes())
    assert receipt["source_members"] == len(manifest)
    assert receipt["supported_targets"] == {"sm_75": "T4", "sm_80": "A100", "sm_89": "L4"}


@pytest.mark.parametrize("existing_suffix", [".zip", ".manifest.json", ".receipt.json"])
def test_no_existing_output_or_sidecar_is_overwritten(tmp_path, existing_suffix):
    project = tmp_path / "project"; gate = fixture(project)
    output = tmp_path / "upload.zip"
    existing = output.with_suffix(existing_suffix); existing.write_text("retain")
    with pytest.raises(FileExistsError):
        pack.package_upload(gate, output, project=project)
    assert existing.read_text() == "retain"


def test_package_refuses_missing_final_audit_module_before_creating_zip(tmp_path):
    project = tmp_path / "project"; gate = fixture(project)
    (project / "tools/exec_feedback_audit.py").unlink()
    output = tmp_path / "upload.zip"
    with pytest.raises(ValueError, match="not ready"):
        pack.package_upload(gate, output, project=project)
    assert not output.exists()
