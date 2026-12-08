"""Package one agent evidence tree, including partial attempts, without credentials."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile


SOURCE_SUFFIXES = {".py", ".toml", ".json", ".md", ".sh", ".cu"}
SOURCE_EXCLUDE = {"__pycache__", "build", "results", "third_party"}
CREDENTIAL_NAMES = {"auth.json", "credentials", "credentials.json", "credentials.json.enc"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def protected(relative):
    return any(part.startswith(".") for part in relative.parts) or relative.name.lower() in CREDENTIAL_NAMES


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def files_under(root):
    """Do not follow symlinks into unrelated runtime or authentication trees."""
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_file() and not any((root.joinpath(*relative.parts[:i])).is_symlink()
                                      for i in range(1, len(relative.parts) + 1)):
            yield path, relative


def package(results, output, project=None):
    root = Path(results).resolve()
    project = Path(project or Path(__file__).resolve().parents[1]).resolve()
    output = Path(output).resolve()
    if not root.is_dir():
        raise ValueError("Evidence directory does not exist")
    if output.is_relative_to(root):
        raise ValueError("Output archive must be outside the evidence directory")
    if output.exists():
        raise FileExistsError("Preserve the previous archive; choose a new --out")
    errors, source_checks, cache_manifest = [], [], []
    source_path = root / "source_effective.zip"
    with zipfile.ZipFile(source_path, "w", zipfile.ZIP_DEFLATED) as source:
        for path, relative in files_under(project):
            if protected(relative) or set(relative.parts) & SOURCE_EXCLUDE or path.suffix not in SOURCE_SUFFIXES:
                continue
            source.writestr("integrated/" + relative.as_posix(), path.read_bytes())
    with zipfile.ZipFile(source_path) as source:
        for environment_path in sorted(root.rglob("environment.json")):
            try:
                environment = json.loads(environment_path.read_text(encoding="utf-8"))
                for relative, expected in environment.get("source_sha256", {}).items():
                    observed = digest(source.read("integrated/" + relative))
                    check = dict(environment=environment_path.relative_to(root).as_posix(),
                                 path=relative, expected=expected, observed=observed, matches=observed == expected)
                    source_checks.append(check)
                    if not check["matches"]:
                        errors.append(dict(path=relative, error="Runtime source changed after inference", environment=check["environment"]))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(dict(path=str(environment_path), error=str(exc)))

    # Only the cake-ir compiler cache is eligible, not arbitrary paths named by a log.
    cache_root = (Path.home() / ".cache" / "cake-ir").resolve()
    library_parents = set()
    for manifest_path in sorted(root.rglob("export.json")):
        try:
            library = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", {}).get("library")
            if not library:
                continue
            library_path = Path(library).resolve()
            if not library_path.is_relative_to(cache_root):
                raise ValueError("Referenced library is outside the cake-ir cache")
            if not library_path.is_file():
                errors.append(dict(path=str(library_path), error="Referenced library missing"))
            library_parents.add(library_path.parent)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(dict(path=str(manifest_path), error=str(exc)))
    with zipfile.ZipFile(root / "compiled_artifacts.zip", "w", zipfile.ZIP_DEFLATED) as cache:
        for parent in sorted(library_parents):
            if not parent.is_dir():
                errors.append(dict(path=str(parent), error="Referenced cache directory missing"))
                continue
            key = digest(str(parent).encode())[:16]
            for path, relative in files_under(parent):
                if protected(relative):
                    errors.append(dict(path=str(path), error="Protected file excluded from cache bundle"))
                    continue
                member = "cache/" + key + "/" + relative.as_posix()
                data = path.read_bytes()
                cache.writestr(member, data)
                cache_manifest.append(dict(original_path=str(path), archive_path=member,
                                           sha256=digest(data), bytes=len(data)))
    write_json(root / "compiled_artifacts_manifest.json", cache_manifest)
    write_json(root / "collection_errors.json", errors)
    report = dict(packaged_utc=datetime.now(timezone.utc).isoformat(),
                  evidence_directory=str(root), source_checks=source_checks,
                  source_matches_executed_hashes=bool(source_checks) and all(c["matches"] for c in source_checks),
                  referenced_cache_entries=len(library_parents), cache_files=len(cache_manifest),
                  collection_errors=errors, experiment_success_not_implied=True)
    write_json(root / "package_report.json", report)
    members = [(path, relative) for path, relative in files_under(root)
               if relative.as_posix() != "SHA256.json"]
    excluded = [relative.as_posix() for _, relative in members if protected(relative)]
    if excluded:
        report["excluded_protected_files"] = excluded
        errors.append(dict(error="Protected files excluded from evidence archive", paths=excluded))
        write_json(root / "package_report.json", report)
        write_json(root / "collection_errors.json", errors)
    members = [(path, relative) for path, relative in members if not protected(relative)]
    manifest = {relative.as_posix(): digest(path.read_bytes()) for path, relative in members}
    write_json(root / "SHA256.json", manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as archive:
        for path, relative in members:
            archive.write(path, relative.as_posix())
        archive.write(root / "SHA256.json", "SHA256.json")
    return dict(archive=str(output), archive_bytes=output.stat().st_size,
                archive_sha256=digest(output.read_bytes()), manifest_files=len(manifest),
                cache_files=len(cache_manifest), collection_errors=errors,
                source_matches_executed_hashes=report["source_matches_executed_hashes"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = package(args.results, args.out)
    print(json.dumps(result))
    return 1 if result["collection_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
