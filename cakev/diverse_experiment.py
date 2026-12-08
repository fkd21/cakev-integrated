"""Run the frozen 72-session feedback-by-controller diverse repair experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import uuid
import zipfile

from .agent_experiment import run_logged
from .diverse_repair import TASKS, starting_variant


CONDITIONS = ["B_simple", "C_simple", "B_v2", "C_v2"]


def agent_prompt(arm, loop, initial):
    text = (
        "Repair the supplied fixed-shape GPU kernel using only cakev MCP tools. "
        "Call describe_task first and follow its exact submit schema. Preserve the supplied source template "
        "and fixed launch schedule. Begin by submitting starting_candidate.diverse_repair exactly with "
        "parent_candidate_id=null. Each later candidate must change exactly one legal parameter from any "
        "previously fully evaluated parent. You may backtrack to any such parent. "
        "Use returned evidence to choose edits. A rejected gate alone does not show whether an edit made "
        "partial progress. The total budget is at most five distinct candidate attempts INCLUDING the seed, "
        "24 charged tool calls, and 900 seconds. Every new selected node consumes an attempt before the "
        "common bounds precheck; a blocked node cannot serve as an evaluated parent. "
        "The precheck only detects newly introduced definite out-of-bounds accesses relative to that parent; "
        "passing it proves neither equivalence nor race freedom. Duplicate submissions consume a tool call "
        "and reuse the first result, including a blocked result; changing the parent does not rescreen that node. "
        "Stop immediately at the first candidate with numeric pass and an accepted verifier gate: the server "
        "automatically records that repair. Call finish with its candidate_id to acknowledge it; no further "
        "search is permitted. There is no latency optimization objective. If the attempt, tool, or time budget "
        "is exhausted without a repair, call finish(null). Do not voluntarily abandon a run with budget remaining. "
        "Keep rationale concise (at most 240 characters) and describe the testable hypothesis. "
        "Base the final explanation on actual feedback. The prescribed starting candidate is "
        + json.dumps(initial, sort_keys=True) + ". "
    )
    if arm == "B":
        text += ("Verifier feedback reveals only gate passed/rejected. A rejected gate means correctness was "
                 "not established; it does not identify a fault. ")
    else:
        text += ("Verifier feedback includes the actual verdict/diagnostics and conservative task-matched "
                 "source mapping. Use reported evidence to target a relevant edit; mapping confidence is explicit "
                 "and suggestions are not proof. Unsupported, timeout, unknown and error remain unproved. ")
    if loop == "v2":
        text += (
            "Maintain the compact evidence state and optional persistent plan queue. Before each non-seed "
            "submission, review the latest observation and the selected evaluated parent's observation using "
            "the exact revision, IDs and statuses returned by the server. Select continue, backtrack, or switch "
            "and explain the decision in at most 240 characters. Acknowledgment is not evidence of resolution: "
            "earlier observations remain tied to their source candidate until actually rechecked. "
            "Save an alternative only when there is a concrete unresolved choice or a useful branch to revisit. "
            "Two alternatives are not required on every step. Queue entries are hypotheses, receive no semantic "
            "precheck until selected, and are never evaluated parents. Use the returned compact delta for normal "
            "steps; request full history only when needed. After an unexpected result reconsider the chosen "
            "branch and any still-pending alternatives. See describe_task for exact review/queue fields."
        )
    return text


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", choices=("codex",), default="codex")
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--target", default="sm_75")
    p.add_argument("--profile", default="diverse_repair")
    p.add_argument("--budget", type=int, default=5)
    p.add_argument("--min-candidates", type=int, default=0)
    p.add_argument("--max-tool-calls", type=int, default=24)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--arms", nargs="+", default=CONDITIONS)
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--preflight", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if (a.agent, a.model, a.target, a.profile, a.budget, a.min_candidates, a.max_tool_calls, a.timeout, a.repeats) != (
            "codex", "gpt-6-luna", "sm_75", "diverse_repair", 5, 0, 24, 900, 3):
        p.error("The complete frozen T4/model/budget protocol is required")
    if a.arms != CONDITIONS or a.tasks != list(TASKS):
        p.error("The frozen 72-session matrix cannot be filtered or reordered")
    from tools.diverse_evidence import load_preflight, expected_matrix
    from tools.summarize_diverse_results import audit_run, collect_report
    root = Path(__file__).resolve().parents[1]
    a.preflight = a.preflight.resolve()
    table = load_preflight(a.preflight)
    if not table["valid"]:
        p.error("Preflight failed independent checks: " + "; ".join(table["errors"]))
    preflight = table["data"]
    protocol_hash = hashlib.sha256((root / "tools/diverse_protocol.md").read_bytes()).hexdigest()
    if preflight["protocol_sha256"] != protocol_hash:
        p.error("Protocol changed since preflight")
    for relative, digest in preflight["source_sha256"].items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != digest:
            p.error("Source changed since preflight: " + relative)
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    matrix = expected_matrix()
    attempt = vars(a) | dict(out=str(a.out), preflight=str(a.preflight),
        preflight_sha256=table["sha256"], protocol_sha256=protocol_hash, expected_matrix=matrix)
    (a.out / "attempt.json").write_text(json.dumps(attempt, indent=2), encoding="utf-8")
    version = run_logged([a.agent, "--version"], a.out / "environment", "cli-version", 30)
    version_text = (a.out / "environment/cli-version-stdout.txt").read_text(encoding="utf-8").strip()
    if version["exit_code"] != 0 or version["timeout"] or version_text != "codex-cli 0.174.0":
        raise SystemExit("Frozen Codex CLI preflight failed: inspect environment logs")
    from cakev_agent import launch
    with zipfile.ZipFile(a.out / "agent_source.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for relative in preflight["source_sha256"]:
            archive.write(root / relative, relative)
        archive.write(root / "tools/diverse_protocol.md", "tools/diverse_protocol.md")
    environment = dict(python=sys.version, platform=platform.platform(), executable=sys.executable,
        cli_path=shutil.which(a.agent), cli_version=version, target=a.target,
        mcp_environment=launch.server_env(), source_sha256=preflight["source_sha256"])
    (a.out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    audits = []
    for matrix_index, entry in enumerate(matrix):
        label = f"{entry['task_id']}-{entry['condition']}-r{entry['repeat']}"
        run = a.out / (label + "-" + uuid.uuid4().hex[:12])
        for directory in ("private", "public", "transcript"):
            (run / directory).mkdir(parents=True, exist_ok=False)
        initial = dict(threads=128, vector_width=1, rewrites=[],
                       diverse_repair=starting_variant(entry["task_id"]).to_dict())
        config = attempt | entry | dict(candidate_budget=5, study="agent", development_target=True,
            repair_case="case_1", starting_candidate=initial, matrix_index=matrix_index)
        (run / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        prompt = agent_prompt(entry["arm"], entry["loop"], initial)
        (run / "public/TASK.md").write_text(prompt + "\n", encoding="utf-8")
        server = [sys.executable, "-m", "cakev.diverse_server", str(run)]
        command = launch.AGENTS[a.agent](run, a.model, prompt, server=server)
        (run / "transcript/command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        status = run_logged(command, run / "transcript", "agent", a.timeout)
        (run / "execution.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        audit = audit_run(run, preflight_path=a.preflight, table=table)
        status.update(completed=audit["passed"], audit_errors=audit["errors"])
        (run / "execution.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        (run / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        audits.append(audit)
        (a.out / "progress.json").write_text(json.dumps(dict(scheduled=len(matrix), finished=len(audits),
            passed=sum(item["passed"] for item in audits), latest=audit), indent=2), encoding="utf-8")
        print(json.dumps(dict(run=str(run), **audit)), flush=True)
    report = collect_report(a.out, a.preflight)
    (a.out / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["protocol_complete"]:
        raise SystemExit("All scheduled sessions attempted; incomplete/invalid outcomes retained")


if __name__ == "__main__":
    main()
