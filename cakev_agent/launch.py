from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import metrics, policy

AGENT_PROMPT = """You are optimizing the launch schedule of one GPU kernel.
You can act only through the tools of the `cakev` MCP server; no other tools are available.

Goal: find an accepted candidate with the lowest latency, and support every performance
claim with measurements that exceed the measurement noise.

Tools:
- `describe_task`: the workload, the schedule parameters, the reference schedule, the budget.
- `verify_schedule`: cheap pre-compile checks with the compiler's diagnostic codes.
- `submit_candidate`: full evaluation. Each new schedule uses one unit of the candidate budget.
  Its timing is measured in interleaved rounds together with the reference schedule.
- `compare_candidates`: re-measure up to 4 submitted candidates against the reference in fresh
  interleaved rounds. It uses no candidate budget, only tool calls.
- `list_candidates`, `list_artifacts`, `read_artifact`: your history and every file the
  evaluation produced: generated CUDA (kernel.cu), the IR (kernel.json), nvcc and ptxas output
  with register and spill usage (build.log), raw timing samples and method (timing.json), and
  feedback.json. Read them whenever a result is unexpected; do not guess at causes.

Protocol for each candidate:
1. State a hypothesis and a predicted effect in `rationale`, for example
   "4 warps per block raise occupancy; expect about 3% lower latency". Change one idea at a time
   so you can tell what caused a difference.
2. Run `verify_schedule` first; fix any diagnostic before you submit.
3. After the result, compare it with your prediction. If they differ, read the artifacts
   and explain the gap before choosing the next candidate.

Rules for performance claims:
- Correctness comes first. A latency means nothing unless the numeric test passed.
- Treat a difference as real only if it is at least 2% and larger than the reported
  round-to-round spread. Otherwise call it a tie, and prefer the simpler schedule.
- Before you name a final best candidate, confirm it with `compare_candidates` against the
  runner-up, and check that it is faster in every round.
- Use the whole candidate budget unless the results show that no remaining schedule can matter.

Final reply: the best candidate's key and parameters, its latency and speedup over the
reference with the measured spread, the comparison that confirmed it, and what the evidence
showed about this kernel. Say plainly when differences were within noise."""


def agent_prompt(arm: str) -> str:
    rules = policy.verification_rules(arm)
    return AGENT_PROMPT + "\n\n" + rules if rules else AGENT_PROMPT


def write_task(run_dir: Path, config: dict) -> None:
    from .workloads import WORKLOADS

    workload = dataclasses.replace(WORKLOADS[config["workload"]], target=config["target"]).describe()
    lines = [
        "# Task",
        "",
        agent_prompt(config["arm"]),
        "",
        "## Workload",
        "",
        "```json",
        json.dumps(workload, indent=2),
        "```",
        "",
        "Candidate budget: %d. Tool call limit: %d." % (config["candidate_budget"], config["max_tool_calls"]),
    ]
    (run_dir / "public" / "TASK.md").write_text("\n".join(lines) + "\n")


def server_command(run_dir: Path) -> list[str]:
    return [sys.executable, "-m", "cakev_agent.server", "--run-dir", str(run_dir)]


def server_env() -> dict[str, str]:
    # CLI MCP children may not inherit the runtime's verifier/toolchain paths.
    # Forward only build/runtime settings; credentials remain in the CLI's own auth store.
    names = ("VOLTA", "VOLTA_SRC", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_PATH",
             "CUDA_VISIBLE_DEVICES", "PATH", "CUDACXX")
    environment = {name: os.environ[name] for name in names if name in os.environ}
    nvcc = shutil.which("nvcc")
    if nvcc and not environment.get("CUDACXX"):
        environment["CUDACXX"] = nvcc
    return environment


def codex_command(run_dir: Path, model: str, prompt: str, *, server: list[str] | None = None) -> list[str]:
    command, *args = server or server_command(run_dir)
    settings = {
        "approval_policy": json.dumps("never"),
        "web_search": json.dumps("disabled"),
        "mcp_servers.cakev.command": json.dumps(command),
        "mcp_servers.cakev.args": json.dumps(args),
        "mcp_servers.cakev.startup_timeout_sec": "60",
        "mcp_servers.cakev.tool_timeout_sec": "900",
        # In exec mode MCP tools require approval by default, and approval_policy=never rejects them.
        "mcp_servers.cakev.default_tools_approval_mode": json.dumps("approve"),
    }
    for key, value in server_env().items():
        settings["mcp_servers.cakev.env." + key] = json.dumps(value)
    # Disable Codex's built-in tools so the agent acts only through cakev MCP tools (docs/design.md §3, rule 1).
    disabled = ["shell_tool", "unified_exec", "view_image", "apps", "plugins", "browser_use",
                "computer_use", "in_app_browser", "multi_agent"]
    result = ["codex", "exec", "-m", model, "--json", "--skip-git-repo-check", "--ephemeral",
              "--ignore-user-config", "-s", "read-only", "-C", str(run_dir / "public")]
    for feature in disabled:
        result += ["--disable", feature]
    for key, value in settings.items():
        result += ["-c", "%s=%s" % (key, value)]
    return result + [prompt]


def claude_command(run_dir: Path, model: str, prompt: str, *, server: list[str] | None = None) -> list[str]:
    command, *args = server or server_command(run_dir)
    config_path = run_dir / "private" / "claude-mcp.json"
    config_path.write_text(
        json.dumps({"mcpServers": {"cakev": {"command": command, "args": args, "env": server_env()}}})
    )
    return ["claude", "-p", prompt, "--model", model,
            "--tools", "", "--strict-mcp-config", "--mcp-config", str(config_path),
            "--allowedTools", "mcp__cakev", "--permission-mode", "dontAsk",
            "--setting-sources", "", "--no-session-persistence",
            "--output-format", "stream-json", "--verbose"]


AGENTS = {"codex": codex_command, "claude": claude_command}


def create_run(args: argparse.Namespace) -> Path:
    from .workloads import WORKLOADS

    run_id = "%s-%s-%s-%s" % (args.workload, args.arm, args.agent, time.strftime("%Y%m%d-%H%M%S"))
    run_dir = (args.runs_dir / run_id).resolve()
    (run_dir / "public").mkdir(parents=True)
    (run_dir / "private").mkdir()
    (run_dir / "transcript").mkdir()
    config = {
        "workload": args.workload,
        "target": args.target or WORKLOADS[args.workload].target,
        "arm": args.arm,
        "agent": args.agent,
        "model": args.model,
        "candidate_budget": args.budget,
        "max_tool_calls": args.max_tool_calls,
        "backends": {"ptx": args.ptx, "gpu": args.gpu, "equivalence": args.equivalence},
    }
    (run_dir / "run.json").write_text(json.dumps(config, indent=2))
    write_task(run_dir, config)
    return run_dir


def main() -> None:
    from .backends import REGISTRY
    from .workloads import WORKLOADS

    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=sorted(AGENTS), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", choices=policy.ARMS, required=True)
    parser.add_argument("--workload", choices=sorted(WORKLOADS), required=True)
    parser.add_argument("--target", help="cake-ir target such as sm_80; defaults to the workload's")
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--max-tool-calls", type=int, default=60)
    parser.add_argument("--timeout", type=int, default=3600, help="seconds")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    for kind in REGISTRY:
        parser.add_argument("--" + kind, choices=sorted(REGISTRY[kind]), default="stub")
    args = parser.parse_args()

    run_dir = create_run(args)
    command = AGENTS[args.agent](run_dir, args.model, agent_prompt(args.arm))
    (run_dir / "transcript" / "command.json").write_text(json.dumps(command, indent=2))
    with (run_dir / "transcript" / "agent.jsonl").open("w") as stdout, (
        run_dir / "transcript" / "agent.stderr"
    ).open("w") as stderr:
        process = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            timeout=args.timeout,
            check=False,
        )
    print("run:", run_dir)
    print("agent exit code:", process.returncode)
    print(json.dumps(metrics.compute(run_dir), indent=2))


if __name__ == "__main__":
    main()
