"""Run real, bounded MCP agents and require an audited final selection."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import uuid
import zipfile

from .agent_audit import REPAIR_CASES, audit_attempt, audit_run, experiment_matrix, starting_candidate
from .local_repair import STARTING_VARIANTS


def agent_prompt(arm, budget, minimum, initial=None, profile=None):
    prompt = (
        "Optimize the fixed-shape elementwise kernel using only cakev MCP tools. "
        "Call describe_task first. submit_candidate takes threads, vector_width, rewrites "
        "(a list), and rationale. Explain your hypothesis before each submission and use "
        "the previous returned feedback to choose the next candidate. "
        f"Use the budget of {budget} distinct candidates; at least {minimum} are required "
        "to demonstrate an iterative run. A duplicate uses no new candidate budget. "
        "Feedback contains candidate_id, accepted, stage, diagnostics, numeric, verifier, "
        "and latency_us. Only accepted candidates are eligible for your final choice. "
        "Call list_candidates, then finish(candidate_id) with an accepted candidate. "
        "The run is incomplete until finish succeeds. Do not call other tools after it. "
        "Your final reply should identify the selection and explain how actual feedback "
        "influenced your changes. Timing applies only to this single-CTA workload; small "
        "timing differences are not evidence of large-workload speedups. "
    )
    if profile == "local_repair":
        prompt = prompt.replace("submit_candidate takes threads, vector_width, rewrites (a list), and rationale.",
            "submit_candidate takes local_repair (cut, offset, guard), parent_candidate_id, and rationale. "
            "Keep the supplied two-store template. Start with parent_candidate_id=null; each later "
            "proposal must name a previously evaluated parent and change exactly one parameter. "
            "You may branch from any previously evaluated parent. Use all five distinct evaluations, including the seed. "
            "Afterward choose the accepted candidate with lowest observed median latency, breaking exact ties by earliest evaluation.")
    if initial is not None:
        prompt += (
            "Begin by submitting this prescribed starting candidate exactly: "
            + json.dumps(initial, sort_keys=True) + ". It counts toward the candidate budget. "
            "After its returned feedback, independently choose subsequent candidates. "
            "If the candidate budget is exhausted and none is accepted, call finish(null) "
            "to record no_accepted_candidate. Base your final explanation on observed tool feedback. "
        )
    if arm == "B":
        prompt += ("The verifier field contains only gate='passed' or gate='rejected'. "
                   "A rejection means correctness was not proved; it does not itself prove a bug. ")
    elif arm == "C":
        prompt += (
            "The verifier field contains gate, verdict, and diagnostics. Use the diagnostic "
            "to explain and adjust the next candidate. inequivalent, race, deadlock, and "
            "out_of_bounds indicate diagnosed correctness problems. unsupported, timeout, "
            "unknown, and error do not establish a bug, but cannot pass the gate. "
        )
    return prompt


def run_logged(command, folder, label, timeout):
    """Retain exact bytes and terminate our POSIX process group, including MCP children."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / (label + "-process.json")
    stdout_path = folder / ("agent.jsonl" if label == "agent" else label + "-stdout.txt")
    stderr_path = folder / ("stderr.txt" if label == "agent" else label + "-stderr.txt")
    started = time.monotonic()
    meta = dict(command=list(command), cwd=str(Path.cwd()), timeout_s=timeout,
                started_utc=datetime.now(timezone.utc).isoformat(), state="starting",
                exit_code=None, timeout=False, error=None, process_group=os.name == "posix")

    def save():
        meta["wall_s"] = time.monotonic() - started
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def kill_owned(process):
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.kill()
        process.wait()

    save()
    process = None
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout,
                                       stderr=stderr, start_new_session=os.name == "posix")
            meta.update(state="running", pid=process.pid)
            save()
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                meta["timeout"] = True
                kill_owned(process)
            meta.update(state="finished", exit_code=process.returncode)
        except OSError as exc:
            meta.update(state="launch_error", error=repr(exc))
        except BaseException as exc:
            meta.update(state="interrupted", error=repr(exc))
            raise
        finally:
            if process is not None:
                kill_owned(process)
            meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
            save()
    return meta


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", choices=("codex", "claude"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--target", default="sm_80")
    p.add_argument("--profile", choices=("smoke", "abc", "repair", "local_repair"), help="Evidence label; inferred from selected scope if omitted")
    p.add_argument("--repair-cases", nargs="+", choices=REPAIR_CASES + tuple(STARTING_VARIANTS), help="Prescribed starting candidates for the repair profile")
    p.add_argument("--preflight", type=Path, help="Completed real-GPU local-domain preflight JSON")
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--min-candidates", type=int, default=2)
    p.add_argument("--max-tool-calls", type=int, default=60)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--arms", nargs="+", choices=("A", "B", "C"), default=["A", "B", "C"])
    p.add_argument("--workloads", nargs="+", choices=("f32_add", "f32_mul"), default=["f32_add", "f32_mul"])
    p.add_argument("--out", type=Path, required=True, help="New attempt directory; never overwrite a prior attempt")
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if not (1 <= a.min_candidates <= a.budget and a.repeats >= 1 and a.timeout > 0
            and a.max_tool_calls >= a.min_candidates + 3):
        p.error("require 1 <= min-candidates <= budget, positive repeats/timeout, and enough tool calls")
    if len(set(a.arms)) != len(a.arms) or len(set(a.workloads)) != len(a.workloads):
        p.error("arms and workloads must not contain duplicates")
    a.profile = a.profile or ("smoke" if len(a.arms) == len(a.workloads) == a.repeats == 1 else "abc")
    if a.profile in ("repair", "local_repair"):
        valid_cases = tuple(STARTING_VARIANTS) if a.profile == "local_repair" else REPAIR_CASES
        a.repair_cases = a.repair_cases or list(valid_cases)
        if not set(a.repair_cases) <= set(valid_cases):
            p.error("repair cases do not match the selected profile")
        if a.min_candidates < 2 or len(set(a.repair_cases)) != len(a.repair_cases):
            p.error("repair requires at least two candidates and distinct repair cases")
    elif a.repair_cases:
        p.error("--repair-cases requires --profile repair")
    preflight_hash = None
    root = Path(__file__).resolve().parents[1]
    protocol = root / "tools/local_repair_protocol.md"
    protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest() if a.profile == "local_repair" else None
    if a.profile == "local_repair":
        if (a.budget, a.min_candidates, a.max_tool_calls) != (5, 5, 24) or not a.preflight:
            p.error("local repair requires budget=min=5, max-tools=24, and --preflight")
        a.preflight = a.preflight.resolve()
        preflight = json.loads(a.preflight.read_text(encoding="utf-8"))
        if preflight.get("status") != "passed" or preflight.get("target") != a.target or preflight.get("protocol_sha256") != protocol_hash:
            p.error("preflight is incomplete or does not match target/protocol")
        for relative, digest in preflight["source_sha256"].items():
            if hashlib.sha256((root / relative).read_bytes()).hexdigest() != digest:
                p.error("source changed since preflight: " + relative)
        preflight_hash = hashlib.sha256(a.preflight.read_bytes()).hexdigest()
    elif a.preflight:
        p.error("--preflight requires --profile local_repair")
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    if a.profile == "local_repair":
        (a.out / "preflight.json").write_bytes(a.preflight.read_bytes())
    attempt = vars(a) | {"out": str(a.out), "preflight": str(a.preflight) if a.preflight else None}
    if a.profile == "local_repair":
        attempt.update(protocol_sha256=protocol_hash, preflight_sha256=preflight_hash)
    matrix = experiment_matrix(attempt)
    if a.profile in ("repair", "local_repair"):
        attempt["expected_matrix"] = matrix
    (a.out / "attempt.json").write_text(json.dumps(attempt, indent=2), encoding="utf-8")
    version = run_logged([a.agent, "--version"], a.out / "environment", "cli-version", 30)
    if version["exit_code"] != 0 or version["timeout"]:
        raise SystemExit("Agent CLI preflight failed; inspect environment logs.")
    from cakev_agent import launch

    source_hashes = {}
    with zipfile.ZipFile(a.out / "agent_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for relative in ("cakev/agent_experiment.py", "cakev/agent_audit.py", "cakev/agent_server.py",
                         "cakev/agent_state.py", "cakev_agent/launch.py", "tools/repair_protocol.md",
                         "tools/summarize_repair_results.py", "cakev/local_repair.py", "cakev/pipeline.py",
                         "cakev/agent_api.py", "cakev/export.py", "cakev/lowering.py", "tools/local_repair_protocol.md",
                         "tools/preflight_local_repair.py", "tools/summarize_local_repair_results.py", "tools/replay_local_random.py"):
            path = root / relative
            if path.exists():
                data = path.read_bytes()
                source_hashes[relative] = hashlib.sha256(data).hexdigest()
                archive.writestr(relative, data)
    environment = dict(python=sys.version, platform=platform.platform(), executable=sys.executable,
                       cli_path=shutil.which(a.agent), cli_version=version, target=a.target,
                       mcp_environment=launch.server_env(), source_sha256=source_hashes)
    (a.out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    for matrix_index, entry in enumerate(matrix):
        workload, arm, repeat = entry["workload"], entry["arm"], entry["repeat"]
        case = entry.get("repair_case")
        label = f"{workload}-{case}-{arm}" if case else f"{workload}-{arm}"
        run = a.out / f"{label}-r{repeat}-{uuid.uuid4().hex[:12]}"
        for directory in ("private", "public", "transcript"):
            (run / directory).mkdir(parents=True, exist_ok=False)
        config = attempt | entry | dict(out=str(a.out), candidate_budget=a.budget, study="agent",
                                        development_target=a.target in ("sm_75", "sm_86"))
        initial = starting_candidate(case) if case else None
        if case:
            config.update(starting_candidate=initial, matrix_index=matrix_index)
        if a.profile == "local_repair":
            config['expected_seed_verdict'] = next(item['seed_verdict'] for item in preflight['seed_checks']
                if item['workload'] == workload and item['repair_case'] == case)
        (run / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        prompt = agent_prompt(arm, a.budget, a.min_candidates, initial, a.profile)
        (run / "public" / "TASK.md").write_text(prompt + "\n", encoding="utf-8")
        server = [sys.executable, "-m", "cakev.agent_server", str(run)]
        command = launch.AGENTS[a.agent](run, a.model, prompt, server=server)
        (run / "transcript" / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        status = run_logged(command, run / "transcript", "agent", a.timeout)
        (run / "execution.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        audit = audit_run(run)
        status.update(completed_selection=audit["selected_candidate_id"] is not None,
                      completed=audit["passed"], outcome=audit["outcome"], audit_errors=audit["errors"])
        (run / "execution.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        (run / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        (a.out / "audit.json").write_text(json.dumps(audit_attempt(a.out), indent=2), encoding="utf-8")
        print(json.dumps(dict(run=str(run), **audit)), flush=True)
        if not audit["passed"] and a.profile not in ("repair", "local_repair"):
            raise SystemExit("Agent run incomplete or invalid; inspect logs before starting further runs.")
    if a.profile in ("repair", "local_repair") and not audit_attempt(a.out)["passed"]:
        raise SystemExit("Repair matrix finished with invalid or incomplete runs; all available evidence is retained.")


if __name__ == "__main__":
    main()
