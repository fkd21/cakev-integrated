"""Run the frozen 27-session held-out executable-diagnostic experiment once."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import traceback
import uuid
import zipfile


CONDITIONS = ["B", "C_text", "C_exec"]
TASK_IDS = ["halo_handoff", "bitclear_pass", "mirrored_branches"]


def expected_matrix(target="sm_75"):
    if target not in ("sm_75", "sm_80", "sm_89"):
        raise ValueError("Frozen target must be sm_75, sm_80 or sm_89")
    rows = []
    for task in TASK_IDS:
        for repeat in range(3):
            for condition in CONDITIONS[repeat:] + CONDITIONS[:repeat]:
                rows.append(dict(task_id=task, workload="f32_mul" if task == "bitclear_pass" else "f32_add",
                    repeat=repeat, arm="B" if condition == "B" else "C", condition=condition, matrix_index=len(rows)))
    return rows


def agent_prompt(condition, initial):
    text = (
        "Repair the supplied fixed-shape GPU kernel using only cakev MCP tools. Call describe_task first. "
        "Evaluate the exact prescribed seed with execute_plan(parent_candidate_id=null, edits=[], rationale=...). "
        "Then choose any previously fully evaluated parent and submit one or two sequential edits. Each edit "
        "is exactly {field,value} and changes one legal parameter. You may call plan_candidates(parent_candidate_id) "
        "for the shared source planner, or choose legal edits directly. Every prefix is actually evaluated and "
        "charged separately; a two-edit plan is not one candidate. Blocking/error stops the sequence, and the "
        "first numerical-pass/verifier-equivalent result automatically commits selection and stops all search. "
        "An intermediate candidate may still be incorrect; keep useful prefixes when another edit is needed. "
        "Every group has the same caps: five candidate attempts INCLUDING the seed, 24 charged tool calls, "
        "64 source inspections, 128 individual witness replays, and 900 seconds. A candidate bounds check or "
        "candidate-versus-known-witness-set inspection costs one source inspection; each witness replay is also "
        "counted. Extraction of source evidence costs an inspection. Cache hits do not repeat that work. "
        "The common selected-edge screen rejects only new definite bounds violations relative to that parent. "
        "Screened-out nodes are not evaluated parents; the seed bypasses blocking. A fully evaluated candidate "
        "is cached; a blocked node may be retried from another legal evaluated parent for another attempt. "
        "No preflight labels are available. Clearing one witness is not proof of correctness; unknown evidence "
        "must not be treated as a rejection. Keep each rationale concise (1--240 characters). Acknowledge an "
        "automatically selected candidate with finish(candidate_id). Without a repair, finish(null) is legal "
        "only after a resource cap is exhausted. Do not voluntarily abandon a run with budget remaining. "
        "There is no kernel-latency optimization objective. The prescribed seed is "
        + json.dumps(initial, sort_keys=True) + ". "
    )
    if condition == "B":
        text += "Verifier feedback gives only gate passed/rejected; rejection alone does not identify a fault or partial progress. "
    else:
        text += "Verifier feedback includes the actual verdict and diagnostic text. Use actual observations to choose targeted edits. "
    if condition == "C_exec":
        text += ("Supported unambiguous source witnesses are retained and replayed by the shared planner. "
                 "It separates repair endpoints from still-useful intermediate prefixes: persistence excludes "
                 "a repair endpoint, not every future path through that candidate. Ambiguous or unsupported "
                 "mapping remains unknown. Plan only from actual evaluated parents and verify every executed prefix.")
    return text


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", choices=("codex",), default="codex")
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--target", choices=("sm_75", "sm_80", "sm_89"), default="sm_75")
    p.add_argument("--profile", default="exec_repair")
    p.add_argument("--budget", type=int, default=5)
    p.add_argument("--max-tool-calls", type=int, default=24)
    p.add_argument("--max-source-inspections", type=int, default=64)
    p.add_argument("--max-witness-replays", type=int, default=128)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--arms", nargs="+", default=CONDITIONS)
    p.add_argument("--tasks", nargs="+", default=TASK_IDS)
    p.add_argument("--preflight", type=Path, required=True)
    p.add_argument("--offline-gate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv=None):
    p = parser(); a = p.parse_args(argv)
    if (a.agent, a.model, a.profile, a.budget, a.max_tool_calls, a.max_source_inspections,
        a.max_witness_replays, a.timeout, a.repeats) != ("codex", "gpt-6-luna", "exec_repair", 5, 24, 64, 128, 900, 3):
        p.error("The complete frozen CLI/model/budget protocol is required")
    if a.arms != CONDITIONS or a.tasks != TASK_IDS:
        p.error("The frozen 27-session matrix cannot be filtered or reordered")
    from .agent_experiment import run_logged
    from .exec_repair import starting_variant
    from tools.preflight_exec import verify_offline_gate, digest, validate_device
    from tools.exec_evidence import load_preflight, audit_run, collect_report
    from cakev_agent import launch
    from .timing import device_info
    project = Path(__file__).resolve().parents[1]
    gate = verify_offline_gate(a.offline_gate, project)
    a.preflight = a.preflight.resolve()
    table = load_preflight(a.preflight)
    if not table["valid"]:
        p.error("Independent preflight validation failed: " + "; ".join(table["errors"]))
    preflight = table["data"]
    if preflight.get("target") != a.target:
        p.error("Preflight GPU target differs from this isolated matrix")
    gpu_profile = validate_device(preflight.get("device", {}), a.target)
    current_device = device_info()
    validate_device(current_device, a.target)
    protocol_hash = digest(project / "tools/exec_protocol.md")
    if preflight["protocol_sha256"] != protocol_hash or preflight["offline_gate_sha256"] != gate["sha256"]:
        p.error("Protocol or offline gate changed since preflight")
    for relative, expected in preflight["source_sha256"].items():
        path = (project / relative).resolve()
        if not path.is_relative_to(project) or not path.is_file() or digest(path) != expected:
            p.error("Source changed since preflight: " + relative)
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    matrix = expected_matrix(a.target)
    attempt = vars(a) | dict(out=str(a.out), preflight=str(a.preflight), offline_gate=str(Path(a.offline_gate).resolve()),
        preflight_sha256=table["sha256"], offline_gate_sha256=gate["sha256"], protocol_sha256=protocol_hash,
        source_sha256=preflight["source_sha256"], expected_matrix=matrix, gpu_profile=gpu_profile,
        device=preflight["device"])
    (a.out / "attempt.json").write_text(json.dumps(attempt, indent=2), encoding="utf-8")
    version = run_logged([a.agent, "--version"], a.out / "environment", "cli-version", 30)
    version_text = (a.out / "environment/cli-version-stdout.txt").read_text(encoding="utf-8").strip()
    if version["exit_code"] != 0 or version["timeout"] or version_text != "codex-cli 0.174.0":
        raise SystemExit("Frozen Codex CLI preflight failed; preserve environment logs")
    with zipfile.ZipFile(a.out / "agent_source.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for relative in preflight["source_sha256"]:
            archive.write(project / relative, relative)
        archive.write(project / "tools/exec_protocol.md", "tools/exec_protocol.md")
    environment = dict(python=sys.version, platform=platform.platform(), executable=sys.executable,
        cli_path=shutil.which(a.agent), cli_version=version, target=a.target,
        device=current_device, gpu_profile=gpu_profile,
        mcp_environment=launch.server_env(), source_sha256=preflight["source_sha256"])
    (a.out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    audits = []
    for index, entry in enumerate(matrix):
        run = a.out / (f"{entry['task_id']}-{entry['condition']}-r{entry['repeat']}-" + uuid.uuid4().hex[:12])
        for directory in ("private", "public", "transcript"):
            (run / directory).mkdir(parents=True, exist_ok=False)
        initial = starting_variant(entry["task_id"]).to_dict()
        config = attempt | entry | dict(candidate_budget=5, study="agent", development_target=a.target == "sm_75",
            repair_case="case_1", starting_candidate=initial, matrix_index=index)
        (run / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        prompt = agent_prompt(entry["condition"], initial)
        (run / "public/TASK.md").write_text(prompt + "\n", encoding="utf-8")
        command = launch.AGENTS[a.agent](run, a.model, prompt,
            server=[sys.executable, "-m", "cakev.exec_server", str(run)])
        (run / "transcript/command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        status = run_logged(command, run / "transcript", "agent", a.timeout)
        (run / "execution.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        try:
            audit = audit_run(run, preflight_path=a.preflight, table=table)
        except Exception:
            trace = traceback.format_exc()
            (run / "audit_exception.txt").write_text(trace, encoding="utf-8")
            audit = dict(passed=False, errors=["Independent audit raised; see audit_exception.txt"], run_dir=str(run), **entry)
        status.update(completed=audit["passed"], audit_errors=audit["errors"])
        (run / "execution.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        (run / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        audits.append(audit)
        (a.out / "progress.json").write_text(json.dumps(dict(scheduled=27, finished=len(audits),
            passed=sum(x["passed"] for x in audits), latest=audit), indent=2), encoding="utf-8")
        print(json.dumps(audit | {"run": str(run)}), flush=True)
    report = collect_report(a.out, a.preflight)
    (a.out / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["protocol_complete"]:
        raise SystemExit("All 27 scheduled sessions attempted; invalid/interrupted outcomes retained without replacement")


if __name__ == "__main__":
    main()
