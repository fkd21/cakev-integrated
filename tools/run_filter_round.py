"""Freeze, preflight, run once, and collect the 27-session held-out experiment.

The preflight stage requires a passed 96-node development audit receipt but no
model authentication. Agents requires the same unchanged receipt and sources,
passed real-GPU preflight, and authenticated codex-cli 0.174.0. No stage retries
or replaces an attempted matrix. Collection preserves failed/partial evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from tools.run_diverse_round import Commands, now, write_json, sha
from tools.package_agent_evidence import files_under, package, protected, SOURCE_EXCLUDE, SOURCE_SUFFIXES
from tools.preflight_filter import verify_offline_gate, validate_device


def frozen_configuration(target="sm_75"):
    if target not in ("sm_75", "sm_80", "sm_89"):
        raise ValueError("Frozen target must be sm_75, sm_80 or sm_89")
    tasks = ("dispatch_scatter", "packet_sweep", "epilogue_readback")
    arms = ("B_plan", "C_text", "C_filter")
    matrix = []
    for task in tasks:
        for repeat in range(3):
            for condition in arms[repeat:] + arms[:repeat]:
                matrix.append(dict(task_id=task, workload="f32_mul" if task == "packet_sweep" else "f32_add",
                    repeat=repeat, condition=condition, arm="B" if condition == "B_plan" else "C", matrix_index=len(matrix)))
    return dict(profile="filter_repair", agent="codex", model="gpt-6-luna", target=target,
        gpu_profile={"sm_75": "t4", "sm_80": "a100", "sm_89": "l4"}[target], full_evaluation_budget=5, token_budget=300000,
        max_tool_calls=24, max_source_inspections=256, max_witness_replays=512, timeout=900, repeats=3,
        arms=list(arms), tasks=list(tasks), cli_version="codex-cli 0.174.0", expected_matrix=matrix)


def freeze(root, gate_path, target="sm_75"):
    gate = verify_offline_gate(gate_path)
    (root / "offline_gate.json").write_bytes(Path(gate_path).read_bytes())
    write_json(root / "offline_gate_binding.json", gate)
    hashes = {}
    with zipfile.ZipFile(root / "source_frozen.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path, relative in files_under(PROJECT):
            if protected(relative) or set(relative.parts) & SOURCE_EXCLUDE or path.suffix not in SOURCE_SUFFIXES:
                continue
            archive.write(path, "integrated/" + relative.as_posix())
            if relative.parts[0] in ("cakev", "cakev_agent", "cakev_verify", "tools", "tests") or relative.name == "pyproject.toml":
                hashes[relative.as_posix()] = sha(path)
    write_json(root / "environment.json", dict(source_sha256=hashes, frozen_utc=now(),
        source_archive="source_frozen.zip", source_archive_sha256=sha(root / "source_frozen.zip"),
        offline_gate_sha256=gate["sha256"], target=target))
    (root / "filter_protocol.md").write_bytes((PROJECT / "tools/filter_protocol.md").read_bytes())
    write_json(root / "round.json", frozen_configuration(target))


def check_frozen(root):
    environment = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    changed = []
    for relative, expected in environment["source_sha256"].items():
        path = (PROJECT / relative).resolve()
        if not path.is_relative_to(PROJECT) or not path.is_file() or sha(path) != expected:
            changed.append(relative)
    if changed:
        raise ValueError("Execution source changed since freeze: " + ", ".join(changed))
    if sha(root / "source_frozen.zip") != environment["source_archive_sha256"]:
        raise ValueError("Frozen source archive changed")
    if (root / "filter_protocol.md").read_bytes() != (PROJECT / "tools/filter_protocol.md").read_bytes():
        raise ValueError("Frozen protocol changed")
    configuration = json.loads((root / "round.json").read_text(encoding="utf-8"))
    if configuration != frozen_configuration(environment.get("target")):
        raise ValueError("Frozen round configuration changed")
    gate = verify_offline_gate(root / "offline_gate.json")
    if gate["sha256"] != environment["offline_gate_sha256"]:
        raise ValueError("Offline gate receipt changed since freeze")
    return gate


def preflight(root, commands, gate_path, target="sm_75"):
    freeze(root, gate_path, target)
    for label, command in (
        ("gpu", ["nvidia-smi"]), ("cuda", ["nvcc", "--version"]),
        ("python", [sys.executable, "--version"]),
        ("packages", [sys.executable, "-m", "pip", "list", "--format=json"]),
        ("cake-ir-commit", ["git", "-C", "third_party/cake-ir", "rev-parse", "HEAD"]),
        ("volta-commit", ["git", "-C", "third_party/volta", "rev-parse", "HEAD"]),
        ("volta-version", [os.environ["VOLTA"], "--version"]),
        ("tests", [sys.executable, "-m", "pytest", "tests", "-q"]),
        ("parser-tests", [sys.executable, "-m", "pytest", "upstream/verifier/tests/test_parse.py", "-q"]),
        ("gpu-preflight", [sys.executable, "-u", "tools/preflight_filter.py", "--target", target,
                           "--offline-gate", root / "offline_gate.json", "--out", root / "preflight"]),
    ):
        commands.run(label, command)
    gate = check_frozen(root)
    from tools.filter_evidence import load_preflight
    table = load_preflight(root / "preflight/preflight.json")
    if not table["valid"]:
        raise ValueError("Independent preflight invalid: " + "; ".join(table["errors"]))
    if table["data"].get("target") != target:
        raise ValueError("Preflight GPU target differs from frozen round")
    gpu_profile = validate_device(table["data"].get("device", {}), target)
    if table["data"]["offline_gate_sha256"] != gate["sha256"]:
        raise ValueError("Preflight used a different offline gate")
    write_json(root / "preflight_ready.json", dict(finished_utc=now(), preflight_sha256=table["sha256"],
        offline_gate_sha256=gate["sha256"], source_archive_sha256=sha(root / "source_frozen.zip"),
        protocol_sha256=sha(root / "filter_protocol.md"), independent_preflight_valid=True,
        target=target, gpu_profile=gpu_profile, device=table["data"]["device"]))


def matrix_command(root, target="sm_75"):
    frozen_configuration(target)
    return [sys.executable, "-u", "-m", "cakev.filter_experiment", "--agent", "codex", "--model", "gpt-6-luna",
        "--target", target, "--full-evaluation-budget", "5", "--token-budget", "300000", "--max-tool-calls", "24", "--max-source-inspections", "256",
        "--max-witness-replays", "512", "--timeout", "900", "--repeats", "3", "--arms", "B_plan", "C_text", "C_filter",
        "--preflight", root / "preflight/preflight.json", "--offline-gate", root / "offline_gate.json", "--out", root / "agents"]


def agents(root, commands):
    if (root / "agents_started.json").exists() or (root / "agents").exists():
        raise FileExistsError("A model matrix was already attempted; preserve it without retry or replacement")
    gate = check_frozen(root)
    target = json.loads((root / "round.json").read_text(encoding="utf-8"))["target"]
    ready = json.loads((root / "preflight_ready.json").read_text(encoding="utf-8"))
    expected = dict(preflight_sha256=sha(root / "preflight/preflight.json"), offline_gate_sha256=gate["sha256"],
        source_archive_sha256=sha(root / "source_frozen.zip"), protocol_sha256=sha(root / "filter_protocol.md"),
        independent_preflight_valid=True, target=target)
    if any(ready.get(key) != value for key, value in expected.items()):
        raise ValueError("Preflight readiness, offline gate or frozen source changed")
    from tools.filter_evidence import load_preflight
    table = load_preflight(root / "preflight/preflight.json")
    if not table["valid"]:
        raise ValueError("Independent preflight recheck failed before model execution")
    if table["data"].get("target") != target:
        raise ValueError("Cross-GPU preflight substitution is prohibited")
    validate_device(table["data"].get("device", {}), target)
    # The runtime itself must still be the requested device, not merely its old receipt.
    from cakev.timing import device_info
    device = device_info()
    validate_device(device, target)
    write_json(root / "agents_device.json", dict(checked_utc=now(), target=target, device=device))
    # Only status/exit code is inspected. No login output or credential data is saved.
    version = subprocess.run(["codex", "--version"], capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    if version != "codex-cli 0.174.0":
        raise ValueError("Frozen protocol requires codex-cli 0.174.0; observed " + version)
    authenticated = subprocess.run(["codex", "login", "status"], stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=30).returncode == 0
    if not authenticated:
        raise ValueError("Complete Codex authentication in the runtime terminal before the agents stage")
    with (root / "agents_started.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(started_utc=now(), cli_version=version, expected_sessions=27,
                       offline_gate_sha256=gate["sha256"], target=target), stream, indent=2)
    commands.run("codex-version", ["codex", "--version"])
    return commands.run("agent-matrix", matrix_command(root, target), check=False)


def collect(root, commands):
    checks = {}
    if (root / "agents/attempt.json").exists():
        try:
            checks["filter-ablation-report"] = commands.run("filter-ablation-report", [sys.executable,
                "tools/filter_evidence.py", "--results", root / "agents", "--preflight", root / "preflight/preflight.json",
                "--out", root / "report"], check=False)
        except Exception as error:
            checks["filter-ablation-report"] = repr(error)
    else:
        checks["agent-matrix"] = "No model matrix was started; preserve partial preflight evidence"
    passed = bool(checks) and all(value == 0 for value in checks.values())
    write_json(root / "collection_status.json", dict(finished_utc=now(), checks=checks, passed=passed))
    return 0 if passed else 1


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=("preflight", "agents", "collect"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", choices=("sm_75", "sm_80", "sm_89"), help="Preflight GPU target (default sm_75); later stages use the frozen target")
    p.add_argument("--offline-gate", type=Path, help="Required for preflight only; copied and frozen into the new evidence root")
    p.add_argument("--archive", type=Path, help="Optional NEW ZIP outside the evidence root; agents/collect only")
    return p


def main(argv=None):
    p = parser(); args = p.parse_args(argv)
    root = args.out.resolve()
    if args.stage == "preflight":
        if args.archive or args.offline_gate is None:
            p.error("preflight requires --offline-gate and does not accept --archive")
        verify_offline_gate(args.offline_gate)
        root.mkdir(parents=True, exist_ok=False)
    elif not root.is_dir() or args.offline_gate is not None:
        p.error("agents/collect require an existing root and use its frozen offline gate")
    elif args.target is not None and args.target != json.loads((root / "round.json").read_text(encoding="utf-8")).get("target"):
        p.error("Requested GPU target differs from the existing isolated round")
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
            preflight(root, commands, args.offline_gate, args.target or "sm_75"); code = 0
        elif args.stage == "agents":
            matrix_code = agents(root, commands)
            report_code = collect(root, commands)
            code = 0 if matrix_code == report_code == 0 else 1
        else:
            code = collect(root, commands)
        status.update(status="passed" if code == 0 else "failed", returncode=code)
    except BaseException as error:
        status.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        print(status["traceback"], file=sys.stderr)
    finally:
        status["finished_utc"] = now(); write_json(status_path, status)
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
