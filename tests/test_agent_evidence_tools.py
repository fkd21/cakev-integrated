"""Downloaded evidence must reject tampering and unsafe archive paths."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import zipfile

import pytest


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "tools" / (name + ".py"))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


pack = module("package_agent_evidence")
verify = module("verify_agent_download")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def bundle(tmp_path, monkeypatch):
    project = tmp_path / "project"
    source = project / "cakev" / "example.py"
    source.parent.mkdir(parents=True)
    source.write_text("print('recorded source')\n", encoding="utf-8")
    root = project / "results" / "evidence"
    write(root / "attempt" / "environment.json", {"source_sha256": {"cakev/example.py": hashlib.sha256(source.read_bytes()).hexdigest()}})
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    library = Path.home() / ".cache/cake-ir/digest/libkernel.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"compiled-library")
    write(root / "attempt/run/private/build/export.json", {"files": {"library": str(library)}})
    output = tmp_path / "archive.zip"
    result = pack.package(root, output, project)
    return output, project, result


def test_full_source_cache_roundtrip_and_local_source_drift(tmp_path, monkeypatch):
    archive, project, result = bundle(tmp_path, monkeypatch)
    assert not result["collection_errors"]
    assert result["source_matches_executed_hashes"]
    checked = verify.validate_archive(archive, project)
    assert checked["source_files_verified"] == checked["cache_files_verified"] == 1
    assert checked["current_source_differences"] == []
    (project / "cakev/example.py").write_text("# changed after run\n", encoding="utf-8")
    checked = verify.validate_archive(archive, project)
    assert len(checked["current_source_differences"]) == 1
    assert checked["source_matches_executed_hashes"]


def test_manifest_tampering_rejected(tmp_path, monkeypatch):
    archive, project, _ = bundle(tmp_path, monkeypatch)
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(archive) as original, zipfile.ZipFile(tampered, "w") as changed:
        for name in original.namelist():
            changed.writestr(name, b"{}" if name == "attempt/environment.json" else original.read(name))
    with pytest.raises(ValueError, match="Manifest hash mismatch"):
        verify.validate_archive(tampered, project)


@pytest.mark.parametrize("name", ["../escape.txt", "/absolute.txt", "C:/escape.txt", "safe\\..\\escape", "a/../b", "a//b", ".codex/auth.json", "a/auth.json", "NUL.txt", "a/file:stream"])
def test_unsafe_zip_member_rejected(name):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(name, "untrusted")
    data.seek(0)
    with zipfile.ZipFile(data) as archive, pytest.raises(ValueError, match="Unsafe"):
        verify.safe_members(archive)


def test_duplicate_members_rejected():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("file", "first")
        archive.writestr("FILE", "second")
    data.seek(0)
    with zipfile.ZipFile(data) as archive, pytest.raises(ValueError, match="duplicate"):
        verify.safe_members(archive)
