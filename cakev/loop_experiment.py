"""Execute the frozen 48-session diagnostic-feedback by repair-loop matrix."""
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
from .hard_repair import starting_variant


def agent_prompt(arm, loop, initial):
    text = (
        "Debug the supplied fixed-shape elementwise kernel using only cakev MCP tools. "
        "Call describe_task first. submit_candidate takes hard_repair (the complete six-parameter object), "
        "parent_candidate_id, and rationale. Preserve the three-store source template and fixed schedule. "
        "Explain your hypothesis in rationale and use returned feedback to choose the next candidate. "
        "Each post-seed candidate changes exactly one legal parameter of any previously evaluated parent. "
        "Use exactly five distinct candidate evaluations including the seed, with at most 24 tool calls "
        "and 900 seconds. A legal duplicate costs a tool call but no new evaluation. "
        "After all five evaluations, call list_candidates then finish with the accepted candidate_id "
        "having the lowest observed median latency; break exact ties by earliest evaluation. "
        "If none is accepted, call finish(null). The run is incomplete until finish succeeds. "
        "Do not call tools after finish. Base your final explanation on actual feedback. "
        "Timing applies only to this fixed-shape single-CTA workload. "
        "Begin by submitting starting_candidate.hard_repair exactly with parent_candidate_id=null: "
        + json.dumps(initial, sort_keys=True) + ". "
    )
    if arm == "B":
        text += "The verifier field reveals only gate passed/rejected. Rejection means correctness was not proved; it does not alone diagnose a bug. "
    else:
        text += ("The verifier field reveals gate, actual verdict/diagnostics, and task-matched hints. "
                 "Use the diagnosis to guide the next edit. Unsupported, timeout, unknown and error are unproved. "
                 "Hints are suggestions, not proofs of repair. ")
    if loop == "new":
        text += (
            "Use the returned evidence_state to distinguish source-candidate observations from properties "
            "not rechecked on the current candidate. A new error type does not establish that earlier faults "
            "are fixed. For seed, set comparison=null. Before each later submit, include comparison with "
            "exactly two alternatives, selected (0 or 1), and reason. Each alternative contains "
            "parent_candidate_id, hard_repair, target, prediction, and risk. Both must be legal single-parameter "
            "edits from evaluated parents and identify different code nodes. Explain the targeted observation "
            "or uncertainty, expected result, possible regression, and why one option is preferred. "
            "Submit the selected alternative's identical parameters/parent; only it will execute. "
            "Treat predictions as hypotheses and reassess them against the returned evidence. "
            "Do not count unselected plans as evaluated or resolved. See describe_task for exact schemas."
        )
    return text


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", choices=("codex",), default="codex")
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--target", default="sm_75")
    p.add_argument("--profile", default="loop_repair")
    p.add_argument("--budget", type=int, default=5)
    p.add_argument("--min-candidates", type=int, default=5)
    p.add_argument("--max-tool-calls", type=int, default=24)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--arms", nargs="+", default=["B_old", "C_old", "B_new", "C_new"])
    p.add_argument("--workloads", nargs="+", default=["f32_add", "f32_mul"])
    p.add_argument("--repair-cases", nargs="+", default=["case_1", "case_2"])
    p.add_argument("--preflight", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    from tools.loop_repair_evidence import load_preflight, expected_matrix
    from tools.summarize_loop_repair_results import audit_run, collect_report
    if (a.agent, a.model, a.target, a.profile, a.budget, a.min_candidates, a.max_tool_calls, a.timeout, a.repeats) != (
            "codex", "gpt-6-luna", "sm_75", "loop_repair", 5, 5, 24, 900, 3):
        p.error("This experiment requires the complete frozen T4/model/budget protocol")
    if (a.arms != ["B_old", "C_old", "B_new", "C_new"] or a.workloads != ["f32_add", "f32_mul"]
            or a.repair_cases != ["case_1", "case_2"]):
        p.error("The frozen 48-session matrix cannot be filtered or reordered")
    root = Path(__file__).resolve().parents[1]
    a.preflight = a.preflight.resolve()
    table = load_preflight(a.preflight)
    if not table["valid"]:
        p.error("Preflight failed independent evidence checks: " + "; ".join(table["errors"]))
    preflight = table["data"]
    protocol_hash = hashlib.sha256((root / "tools/loop_repair_protocol.md").read_bytes()).hexdigest()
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
        archive.write(root / "tools/loop_repair_protocol.md", "tools/loop_repair_protocol.md")
    environment = dict(python=sys.version, platform=platform.platform(), executable=sys.executable,
                       cli_path=shutil.which(a.agent), cli_version=version, target=a.target,
                       mcp_environment=launch.server_env(), source_sha256=preflight["source_sha256"])
    (a.out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    audits = []
    for matrix_index, entry in enumerate(matrix):
        label = f"{entry['workload']}-{entry['repair_case']}-{entry['condition']}-r{entry['repeat']}"
        run = a.out / (label + "-" + uuid.uuid4().hex[:12])
        for directory in ("private", "public", "transcript"):
            (run / directory).mkdir(parents=True, exist_ok=False)
        initial = dict(threads=128, vector_width=1, rewrites=[], hard_repair=starting_variant(entry["repair_case"]).to_dict())
        config = attempt | entry | dict(candidate_budget=5, study="agent", development_target=True,
                                        starting_candidate=initial, matrix_index=matrix_index)
        (run / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        prompt = agent_prompt(entry["arm"], entry["loop"], initial)
        (run / "public/TASK.md").write_text(prompt + "\n", encoding="utf-8")
        server = [sys.executable, "-m", "cakev.loop_server", str(run)]
        command = launch.AGENTS[a.agent](run, a.model, prompt, server=server)
        (run / "transcript/command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        status = run_logged(command, run / "transcript", "agent", a.timeout)
        (run / "execution.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        audit = audit_run(run, preflight_path=a.preflight, table=table)
        status.update(completed=audit["passed"], audit_errors=audit["errors"])
        (run / "execution.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        (run / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        audits.append(audit)
        (a.out / "progress.json").write_text(json.dumps(dict(scheduled=48, finished=len(audits),
            passed=sum(item["passed"] for item in audits), latest=audit), indent=2), encoding="utf-8")
        print(json.dumps(dict(run=str(run), **audit)), flush=True)
    report = collect_report(a.out, a.preflight)
    (a.out / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["protocol_complete"]:
        raise SystemExit("All scheduled sessions attempted; incomplete/invalid outcomes retained for analysis")


if __name__ == "__main__":
    main()
