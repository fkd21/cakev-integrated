"""Independent native App Server, public-tool and observed-token audit.

This module does not import the agent harness or its normalizer. Native usage is
cumulative: repeated notifications are not added together. Unknown usage and
service interruptions remain explicit, with all available input bytes retained.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path, PurePosixPath


TOOLS = {"describe_task", "execute_plan", "list_candidates", "finish"}
DISABLED = {"shell_tool", "unified_exec", "view_image", "apps", "plugins",
            "browser_use", "computer_use", "in_app_browser", "multi_agent"}
THRESHOLD = 300000
UNIT = "input_tokens_plus_output_tokens_including_cached_input"
ENFORCEMENT = "interrupt_on_native_usage_update"


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _same_path(left, right):
    return str(left).replace("\\", "/").rstrip("/") == str(right).replace("\\", "/").rstrip("/")


def _usage(total):
    if not isinstance(total, dict):
        raise ValueError("missing native cumulative usage")
    names = dict(input_tokens="inputTokens", cached_input_tokens="cachedInputTokens",
                 output_tokens="outputTokens", reasoning_output_tokens="reasoningOutputTokens")
    result = {key: total.get(native) for key, native in names.items()}
    if any(type(value) is not int or value < 0 for value in result.values()):
        raise ValueError("native counters must be nonnegative integers")
    if result["cached_input_tokens"] > result["input_tokens"]:
        raise ValueError("cached input exceeds input")
    if result["reasoning_output_tokens"] > result["output_tokens"]:
        raise ValueError("reasoning output exceeds output")
    result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
    if total.get("totalTokens") != result["total_tokens"]:
        raise ValueError("native total differs from input plus output")
    return result


def _item(item):
    """The declared transcript projection, independently implemented."""
    result = deepcopy(item)
    kind = result.get("type")
    if kind == "userMessage":
        return None
    if kind in ("mcpToolCall", "agentMessage"):
        result["type"] = {"mcpToolCall": "mcp_tool_call", "agentMessage": "agent_message"}[kind]
    return result


def _payloads(result):
    if not isinstance(result, dict):
        return []
    values = []
    if result.get("structuredContent") is not None:
        values.append(result["structuredContent"])
    for block in result.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            try:
                values.append(json.loads(block.get("text", "")))
            except (ValueError, TypeError):
                pass
    return values


def audit_transcript(run_dir, config, calls, evidence, errors):
    """Return observed facts; append errors instead of erasing partial sessions.

    ``evidence`` is the shared Evidence byte-inventory reader. Process validity
    and the legitimate exhausted-selection rule remain the caller's decision.
    """
    root = Path(run_dir)
    initial_errors = len(errors)

    def check(ok, message):
        if not ok:
            errors.append("filter transcript: " + message)

    native = evidence.jsonl(root / "transcript/appserver.jsonl", errors)
    requests = evidence.jsonl(root / "transcript/requests.jsonl", errors)
    normalized = evidence.jsonl(root / "transcript/agent.jsonl", errors)
    process = evidence.json(root / "transcript/agent-process.json", errors) or {}
    execution = evidence.json(root / "execution.json", errors) or {}
    command = evidence.json(root / "transcript/command.json", errors)
    isolation = evidence.json(root / "transcript/config_isolation.json", errors) or {}
    inventory = evidence.json(root / "transcript/mcp_inventory.json", errors) or {}
    stop = evidence.json(root / "private/external_budget_stop.json", errors, required=False)
    attempts = evidence.jsonl(root / "private/attempts.jsonl", errors)
    try:
        task_text = evidence.text(root / "public/TASK.md").rstrip("\r\n")
        evidence.text(root / "transcript/stderr.txt")
    except (OSError, UnicodeError) as exc:
        errors.append("filter transcript: missing task/stderr: " + str(exc))
        task_text = None

    check(bool(native), "native event stream is empty")
    check(isinstance(command, list) and command[:4] == ["codex", "app-server", "--listen", "stdio://"],
          "wrong App Server command")
    settings, disabled = {}, set()
    if isinstance(command, list):
        for i, value in enumerate(command[:-1]):
            if value == "--disable":
                disabled.add(command[i + 1])
            if value == "-c" and isinstance(command[i + 1], str) and "=" in command[i + 1]:
                key, value = command[i + 1].split("=", 1)
                try:
                    settings[key] = json.loads(value)
                except ValueError:
                    settings[key] = value
    check(DISABLED <= disabled, "builtin execution/delegation tools are not all disabled")
    for name, value in {"approval_policy": "never", "web_search": "disabled",
                        "mcp_servers.cakev.default_tools_approval_mode": "approve"}.items():
        check(settings.get(name) == value, "missing runtime setting " + name)
    server_args = settings.get("mcp_servers.cakev.args")
    check(isinstance(server_args, list) and len(server_args) == 3 and
          server_args[:2] == ["-m", "cakev.filter_server"], "wrong MCP server entry point")
    remote_run = server_args[-1] if isinstance(server_args, list) and server_args else None
    check(str(remote_run).replace("\\", "/").rstrip("/").split("/")[-1] == root.name,
          "MCP server run identity differs")
    paths = {str(row.get("path")).replace("\\", "/") for row in isolation.get("checks", [])}
    public = PurePosixPath(str(remote_run).replace("\\", "/")) / "public"
    expected_paths = {"/etc/codex/config.toml", "/etc/codex/managed_config.toml"}
    for parent in (public, *public.parents):
        expected_paths.update(str(parent / name) for name in (".codex/config.toml", "AGENTS.md", "AGENTS.override.md"))
    # User configuration may use CODEX_HOME, so the receipt records that root's
    # three checks without reading any credential data or assuming a home path.
    extra_roots = {PurePosixPath(path).parent for path in paths if path.endswith("/config.toml")}
    user_checks = any({str(parent/name) for name in ("config.toml", "AGENTS.md", "AGENTS.override.md")} <= paths
                      for parent in extra_roots)
    isolation_valid = bool(isolation.get("schema") == "cakev.clean-config-check/v1" and isolation.get("passed") is True and
        expected_paths <= paths and user_checks and len(paths) == len(isolation.get("checks", [])) and
        all(row.get("exists") is False for row in isolation.get("checks", [])))
    check(isolation_valid, "startup configuration/instruction isolation receipt is incomplete or failed")
    servers = inventory.get("data", [])
    inventory_valid = bool(not inventory.get("nextCursor") and len(servers) == 1 and servers[0].get("name") == "cakev")
    tool_names = set()
    if inventory_valid:
        server = servers[0]
        descriptors = server.get("tools", {})
        tool_names = {tool.get("name", key) for key, tool in descriptors.items()}
        inventory_valid = (tool_names == TOOLS and len(descriptors) == 4 and not server.get("toolsError") and
                           not server.get("resources") and not server.get("resourceTemplates"))
        for key, descriptor in descriptors.items():
            name = descriptor.get("name", key)
            schema = descriptor.get("inputSchema") or {}
            fields = {"menu_revision", "plan_id", "rationale"} if name == "execute_plan" else {"candidate_id"} if name == "finish" else set()
            inventory_valid = inventory_valid and schema.get("type") == "object" and set(schema.get("properties", {})) == fields
            inventory_valid = inventory_valid and set(schema.get("required", [])) == fields
    check(inventory_valid, "MCP inventory is not exactly the four protocol tool schemas without resources")

    by_method = {}
    for request in requests:
        if isinstance(request, dict) and request.get("method"):
            by_method.setdefault(request["method"], []).append(request)
    for method in ("initialize", "initialized", "thread/start", "mcpServerStatus/list", "turn/start"):
        check(len(by_method.get(method, [])) == 1, "expected exactly one " + method)
    starts = by_method.get("thread/start", [])
    turns = by_method.get("turn/start", [])
    if starts:
        params = starts[0].get("params") or {}
        check(params.get("model") == config.get("model") == "gpt-6-luna", "requested model changed")
        check(params.get("approvalPolicy") == "never" and params.get("sandbox") == "read-only" and
              params.get("ephemeral") is True, "thread isolation settings changed")
        check(_same_path(params.get("cwd"), str(remote_run) + "/public"), "thread cwd is not the public run directory")
        check(params.get("developerInstructions") == "Use only the cakev MCP tools. Do not use filesystem, shell, browser, delegation or any other tools.",
              "shared developer instructions changed")
        check(not params.get("dynamicTools") and not params.get("selectedCapabilityRoots"), "extra runtime capabilities requested")
    if turns:
        check(turns[0].get("params", {}).get("input") == [dict(type="text", text=task_text)],
              "sent task prompt differs from saved public prompt")

    projected, usages, completed_tools = [], [], []
    started_tools, finished_ids, models = {}, set(), []
    thread_id = turn_id = turn_status = turn_error = None
    native_complete = 0
    first_crossing = None
    request_failures, server_requests, inventory_responses = [], [], []
    for sequence, event in enumerate(native, 1):
        if not isinstance(event, dict):
            check(False, "non-object native event")
            continue
        method, params = event.get("method"), event.get("params") or {}
        if event.get("error") and "id" in event:
            request_failures.append(event["error"])
        if event.get("id") == 1 and "result" in event:
            result = event["result"]
            thread_id = (result.get("thread") or {}).get("id")
            projected.append(dict(type="thread.started", thread_id=thread_id))
            if result.get("model"):
                models.append(result["model"])
        elif event.get("id") == 2 and "result" in event:
            turn_id = (event["result"].get("turn") or {}).get("id")
        elif event.get("id") == 3 and "result" in event:
            inventory_responses.append(event["result"])
        elif method == "turn/started":
            observed = params.get("turn", {}).get("id")
            check(turn_id in (None, observed), "native turn identity changed")
            turn_id = observed
            projected.append(dict(type="turn.started"))
        elif method == "thread/tokenUsage/updated":
            check(params.get("threadId") == thread_id and params.get("turnId") == turn_id,
                  "usage belongs to another thread/turn")
            try:
                value = _usage((params.get("tokenUsage") or {}).get("total"))
                if usages:
                    check(all(value[key] >= usages[-1]["usage"][key] for key in value), "cumulative token counters decreased")
                usages.append(dict(sequence=sequence, usage=value))
                if value["total_tokens"] >= THRESHOLD and first_crossing is None:
                    first_crossing = usages[-1]
            except (ValueError, TypeError) as exc:
                check(False, str(exc))
        elif method in ("item/started", "item/completed"):
            check(params.get("threadId") == thread_id and params.get("turnId") == turn_id,
                  "item belongs to another thread/turn")
            item = params.get("item") or {}
            projection = _item(item)
            if projection is not None:
                projected.append(dict(type=method.replace("/", "."), item=projection))
            check(item.get("type") in {"userMessage", "reasoning", "agentMessage", "mcpToolCall"},
                  "unexpected native item/tool: " + str(item.get("type")))
            if item.get("type") == "mcpToolCall":
                check(item.get("server") == "cakev" and item.get("tool") in TOOLS, "non-protocol MCP tool exposed or invoked")
                item_id = item.get("id")
                if method == "item/started":
                    check(item_id not in started_tools, "duplicate MCP start")
                    started_tools[item_id] = item
                else:
                    check(item_id in started_tools and item_id not in finished_ids, "MCP completion lacks a unique start")
                    finished_ids.add(item_id)
                    origin = started_tools.get(item_id, {})
                    check(all(origin.get(k) == item.get(k) for k in ("server", "tool", "arguments")), "MCP identity/arguments changed during call")
                    completed_tools.append(item)
        elif method == "turn/completed":
            native_complete += 1
            turn = params.get("turn") or {}
            check(turn.get("id") == turn_id, "completed turn identity changed")
            turn_status, turn_error = turn.get("status"), turn.get("error")
            if usages:
                projected.append(dict(type="turn.completed", usage=usages[-1]["usage"], native_turn_status=turn_status))
        if method and "id" in event:
            server_requests.append(method)
    usage = deepcopy(usages[-1]["usage"]) if usages else None
    if usage is not None and not native_complete:
        projected.append(dict(type="turn.completed", usage=usage, native_turn_status=turn_status or "interrupted"))
    check(normalized == projected, "normalized transcript is not the exact native-event projection")
    check(native_complete <= 1, "multiple native completed turns")
    check(len(completed_tools) == len(calls), "MCP completions differ from durable call count")
    check(set(started_tools) == finished_ids, "unfinished MCP call remains")
    for item, call in zip(completed_tools, calls):
        check(item.get("tool") == call.get("name") and item.get("arguments") == call.get("arguments"),
              "MCP identity/arguments/order differ from durable ledger")
        check(item.get("status") == "completed" and item.get("error") is None, "MCP call failed")
        payloads = _payloads(item.get("result"))
        check(call.get("response") in payloads, "MCP response differs from durable public response")
        check(all(value == call.get("response") for value in payloads), "MCP text/structured responses disagree")
    if turns:
        check(turns[0].get("params", {}).get("threadId") == thread_id, "requested turn belongs to another thread")
    discoveries = by_method.get("mcpServerStatus/list", [])
    if discoveries:
        check(discoveries[0].get("params") == dict(threadId=thread_id, detail="full", limit=100),
              "MCP discovery did not inspect the complete thread inventory")
        if starts and turns:
            check(requests.index(starts[0]) < requests.index(discoveries[0]) < requests.index(turns[0]),
                  "model turn requested before tool inventory gate")
    check(inventory_responses == [inventory], "saved MCP inventory differs from native discovery response")
    for params in [request.get("params") or {} for request in by_method.get("turn/interrupt", [])]:
        check(params == dict(threadId=thread_id, turnId=turn_id), "interrupt targets another thread/turn")
    check(len(by_method.get("turn/interrupt", [])) <= 1, "duplicate interrupts")
    allowed = {"initialize", "initialized", "thread/start", "mcpServerStatus/list", "turn/start", "turn/interrupt"}
    check(not (set(by_method) - allowed), "unexpected harness request methods: " + str(sorted(set(by_method) - allowed)))
    check(not server_requests, "unexpected approval/elicitation/dynamic-tool request")
    check(not request_failures, "native request failed")

    for key, value in dict(command=command, requested_model=config.get("model"), token_budget=THRESHOLD,
                           token_budget_unit=UNIT, token_budget_enforcement=ENFORCEMENT,
                           thread_id=thread_id, turn_id=turn_id, turn_status=turn_status,
                           usage=usage, usage_updates=len(usages), native_events=len(native)).items():
        check(process.get(key) == value, "agent process metadata mismatch: " + key)
    check(process.get("harness") == "codex-app-server-stdio" and process.get("timeout_s") == 900,
          "wrong process harness/time limit")
    if models:
        check(process.get("thread_start_model") == models[0], "observed model metadata changed")
    check(process.get("mcp_tools") == sorted(tool_names), "process MCP inventory differs")
    check(all(execution.get(k) == v for k, v in process.items()), "execution.json differs from final process record")
    check(_finite(process.get("wall_s")), "missing actual process wall time")
    check(process.get("token_budget_exhausted") is (first_crossing is not None), "threshold-crossing flag differs")
    overshoot = max(0, usage["total_tokens"] - THRESHOLD) if usage else 0
    check(process.get("token_overshoot") == overshoot, "final observed token overshoot differs")

    token_valid = wall_valid = False
    if stop is not None:
        check(stop.get("schema") == "cakev.external-budget-stop/v1", "unknown external stop schema")
        reason = stop.get("reason")
        if reason == "token_budget_exhausted":
            token_valid = bool(first_crossing and stop.get("usage") == first_crossing["usage"] and
                stop.get("event_sequence") == first_crossing["sequence"] and stop.get("threshold") == THRESHOLD and
                stop.get("token_budget") == THRESHOLD and stop.get("token_overshoot") == first_crossing["usage"]["total_tokens"]-THRESHOLD)
            check(token_valid, "token stop is not bound to first observed threshold crossing")
        elif reason == "wall_time_budget_exhausted":
            try:
                elapsed = (datetime.fromisoformat(stop["observed_utc"]) - datetime.fromisoformat(process["started_utc"])).total_seconds()
                previous = [u for u in usages if u["sequence"] <= stop.get("event_sequence", -1)]
                wall_valid = elapsed >= 900 and stop.get("usage") == (previous[-1]["usage"] if previous else None)
            except (ValueError, TypeError, KeyError):
                wall_valid = False
            check(wall_valid and process.get("timeout") is True, "wall stop lacks elapsed-time/usage evidence")
        else:
            check(False, "unknown external stop reason")
        check(bool(by_method.get("turn/interrupt")) or not (thread_id and turn_id), "external stop did not request native interrupt")
        try:
            stop_time = datetime.fromisoformat(stop["observed_utc"])
            for attempt in attempts:
                if attempt.get("full_evaluation_charged"):
                    check(datetime.fromisoformat(attempt["started_utc"]) < stop_time,
                          "new charged full attempt started after external stop")
        except (ValueError, TypeError, KeyError):
            check(False, "external stop/attempt timestamp missing")
    else:
        check(first_crossing is None, "threshold crossing lacks durable external stop")
        check(not by_method.get("turn/interrupt"), "interrupt lacks durable external stop")
        check(process.get("timeout") is False, "wall timeout lacks durable external stop")
    if usage is None:
        check(False, "native token usage unavailable; cost is unknown")
    service_rejected = "flagged" in json.dumps(turn_error or {}).lower() and "policy" in json.dumps(turn_error or {}).lower()
    check(not turn_error, "native turn contains a service error")
    if turn_status != "completed" and not (token_valid or wall_valid):
        check(False, "native turn failed/interrupted without validated resource stop")
    return dict(usage=usage, usage_known=usage is not None, observed_models=sorted(set(models)),
        requested_model=config.get("model"), native_usage_records=len(usages), model_turns=native_complete,
        native_turn_status=turn_status, native_turn_error=turn_error, model_service_rejection=service_rejected,
        token_stop_valid=token_valid, wall_stop_valid=wall_valid, final_stop=stop,
        token_budget_exhausted=first_crossing is not None, token_overshoot=overshoot,
        configuration_isolation_valid=isolation_valid, mcp_inventory_valid=inventory_valid,
        native_mcp_completions=len(completed_tools), unfinished_mcp_calls=len(set(started_tools)-finished_ids),
        native_request_failures=request_failures, transcript_valid=len(errors) == initial_errors)
