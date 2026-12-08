"""Run the frozen T4 hard-domain four-condition course experiment in separate durable stages.

Run from an installed Linux GPU checkout. ``preflight`` needs no model login;
``agents`` requires an authenticated Codex CLI and never retries a matrix;
``collect`` audits and packages existing observations without model calls.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from tools.package_agent_evidence import files_under, package, protected, SOURCE_EXCLUDE, SOURCE_SUFFIXES


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Commands:
    def __init__(self, root):
        self.root = root / "commands"
        self.root.mkdir(exist_ok=True)
        self.sequence = len(list(self.root.glob("*.json")))

    def run(self, label, command, *, check=True):
        self.sequence += 1
        stem = self.root / f"{self.sequence:03d}-{label}"
        meta = dict(argv=[str(x) for x in command], cwd=str(PROJECT), started_utc=now(), status="running")
        write_json(stem.with_suffix(".json"), meta)
        start = time.monotonic()
        code = None
        try:
            with stem.with_suffix(".log").open("xb") as log:
                with subprocess.Popen(meta["argv"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
                    try:
                        while chunk := proc.stdout.read(4096):
                            log.write(chunk)
                            log.flush()
                            print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
                        code = proc.wait()
                    except BaseException:
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        raise
            meta.update(returncode=code, status="passed" if code == 0 else "failed")
        except BaseException as exc:
            meta.update(status="failed", error=repr(exc))
            raise
        finally:
            meta.update(finished_utc=now(), elapsed_s=time.monotonic() - start)
            write_json(stem.with_suffix(".json"), meta)
        if check and code:
            raise subprocess.CalledProcessError(code, meta["argv"])
        return code


def frozen_configuration():
    # Load this dependency-free audit module without importing GPU/compiler setup.
    spec = importlib.util.spec_from_file_location("local_round_audit", PROJECT / "tools/loop_repair_evidence.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    config = dict(profile="loop_repair", agent="codex", model="gpt-6-luna", target="sm_75",
                  budget=5, min_candidates=5, max_tool_calls=24, timeout=900, repeats=3,
                  arms=["B_old", "C_old", "B_new", "C_new"], workloads=["f32_add", "f32_mul"],
                  repair_cases=["case_1", "case_2"], cli_version="codex-cli 0.174.0",
                  random_trials_per_case=1000, random_master_seed=20261205)
    config["expected_matrix"] = audit.expected_matrix()
    return config


def freeze(root):
    hashes = {}
    with zipfile.ZipFile(root / "source_frozen.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path, relative in files_under(PROJECT):
            if protected(relative) or set(relative.parts) & SOURCE_EXCLUDE or path.suffix not in SOURCE_SUFFIXES:
                continue
            archive.write(path, "integrated/" + relative.as_posix())
            # These directories contain the executed implementation and analysis.
            if relative.parts[0] in ("cakev", "cakev_agent", "cakev_verify", "tools", "tests") or relative.name == "pyproject.toml":
                hashes[relative.as_posix()] = sha(path)
    write_json(root / "environment.json", dict(source_sha256=hashes, frozen_utc=now(),
               source_archive="source_frozen.zip", source_archive_sha256=sha(root / "source_frozen.zip")))
    (root / "loop_repair_protocol.md").write_bytes((PROJECT / "tools/loop_repair_protocol.md").read_bytes())
    write_json(root / "round.json", frozen_configuration())


def check_frozen(root):
    metadata = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    changed = [name for name, expected in metadata["source_sha256"].items()
               if not (PROJECT / name).is_file() or sha(PROJECT / name) != expected]
    if changed:
        raise ValueError("Execution sources changed since freeze: " + ", ".join(changed))
    if json.loads((root / "round.json").read_text(encoding="utf-8")) != frozen_configuration():
        raise ValueError("Round configuration changed since freeze")


def preflight(root, commands):
    freeze(root)
    for label, command in (
        ("gpu", ["nvidia-smi"]), ("cuda", ["nvcc", "--version"]),
        ("python", [sys.executable, "--version"]),
        ("packages", [sys.executable, "-m", "pip", "list", "--format=json"]),
        ("cake-ir-commit", ["git", "-C", "third_party/cake-ir", "rev-parse", "HEAD"]),
        ("volta-commit", ["git", "-C", "third_party/volta", "rev-parse", "HEAD"]),
        ("volta-version", [os.environ["VOLTA"], "--version"]),
        ("tests", [sys.executable, "-m", "pytest", "tests", "-q"]),
        ("parser-tests", [sys.executable, "-m", "pytest", "upstream/verifier/tests/test_parse.py", "-q"]),
        ("gpu-preflight", [sys.executable, "-u", "tools/preflight_loop_repair.py", "--target", "sm_75", "--out", root / "preflight"]),
        ("random-replay", [sys.executable, "tools/replay_loop_random.py", "--preflight", root / "preflight/preflight.json",
                           "--out", root / "random", "--trials-per-case", "1000", "--seed", "20261205"]),
    ):
        commands.run(label, command)
    check_frozen(root)
    write_json(root / "preflight_ready.json", dict(finished_utc=now(),
        preflight_sha256=sha(root / "preflight/preflight.json"),
        random_report_sha256=sha(root / "random/loop_random_report.json")))


def agents(root, commands):
    check_frozen(root)
    ready = json.loads((root / "preflight_ready.json").read_text(encoding="utf-8"))
    if (ready.get("preflight_sha256") != sha(root / "preflight/preflight.json") or
            ready.get("random_report_sha256") != sha(root / "random/loop_random_report.json")):
        raise ValueError("Completed preflight/replay evidence changed before model execution")
    data = json.loads((root / "preflight/preflight.json").read_text(encoding="utf-8"))
    if data.get("status") != "passed" or data.get("target") != "sm_75":
        raise ValueError("A passed T4 preflight is required")
    # Do not preserve login output, credentials, or authentication material.
    version = subprocess.run(["codex", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    if version != "codex-cli 0.174.0":
        raise ValueError("Frozen protocol requires codex-cli 0.174.0; observed " + version)
    authenticated = subprocess.run(["codex", "login", "status"], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=30).returncode == 0
    if not authenticated:
        raise ValueError("Complete Codex login in the runtime terminal, then run the agents stage")
    # Exclusive marker prohibits an automatic or accidental replacement matrix.
    with (root / "agents_started.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(started_utc=now(), cli_version=version, expected_sessions=48), stream, indent=2)
    commands.run("codex-version", ["codex", "--version"])
    return commands.run("agent-matrix", [sys.executable, "-u", "-m", "cakev.loop_experiment",
        "--agent", "codex", "--model", "gpt-6-luna", "--target", "sm_75", 
        "--repair-cases", "case_1", "case_2", "--budget", "5", "--min-candidates", "5",
        "--max-tool-calls", "24", "--timeout", "900", "--repeats", "3", "--arms", "B_old", "C_old", "B_new", "C_new",
        "--workloads", "f32_add", "f32_mul", "--preflight", root / "preflight/preflight.json",
        "--out", root / "agents"], check=False)


def collect(root, commands):
    results = {}
    if (root / "agents/attempt.json").exists():
        for label, command in (
            ("loop-repair-report", [sys.executable, "tools/summarize_loop_repair_results.py", "--results", root / "agents",
                                    "--preflight", root / "preflight/preflight.json", "--out", root / "report"]),
        ):
            try:
                results[label] = commands.run(label, command, check=False)
            except Exception as exc:
                results[label] = repr(exc)
    else:
        results["agent-matrix"] = "No model matrix was started; preserve partial preflight evidence"
    write_json(root / "collection_status.json", dict(finished_utc=now(), checks=results,
               passed=bool(results) and all(value == 0 for value in results.values())))
    return 0 if results and all(value == 0 for value in results.values()) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("preflight", "agents", "collect"))
    parser.add_argument("--out", type=Path, required=True, help="Fresh evidence root for preflight; same root for later stages")
    parser.add_argument("--archive", type=Path, help="Optional new ZIP outside --out; agents/collect only")
    args = parser.parse_args(argv)
    root = args.out.resolve()
    if args.stage == "preflight":
        if args.archive:
            parser.error("Use collect to package preflight evidence")
        root.mkdir(parents=True, exist_ok=False)
    elif not root.is_dir():
        parser.error("Existing preflight evidence root is required")
    os.chdir(PROJECT)
    os.environ.setdefault("VOLTA", str(PROJECT / "build/volta/release/volta"))
    os.environ.setdefault("VOLTA_SRC", str(PROJECT / "third_party/volta"))
    commands = Commands(root)
    status = dict(stage=args.stage, started_utc=now(), status="running")
    status_path = root / (args.stage + "-status-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    write_json(status_path, status)
    code = 1
    try:
        if args.stage == "preflight":
            preflight(root, commands)
            code = 0
        elif args.stage == "agents":
            matrix_code = agents(root, commands)
            audit_code = collect(root, commands)
            code = 0 if matrix_code == audit_code == 0 else 1
        else:
            code = collect(root, commands)
        status.update(status="passed" if code == 0 else "failed", returncode=code)
    except BaseException as exc:
        status.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        print(status["traceback"], file=sys.stderr)
    finally:
        status["finished_utc"] = now()
        write_json(status_path, status)
        if args.archive:
            receipt = package(root, args.archive, project=PROJECT)
            write_json(Path(str(args.archive.resolve()) + ".receipt.json"), receipt)
            print(json.dumps(receipt), flush=True)
            if receipt["collection_errors"]:
                code = 1
    print(json.dumps(dict(stage=args.stage, out=str(root), returncode=code)), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
