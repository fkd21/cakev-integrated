"""One fresh Codex App Server session with observable token-budget stopping.

The same Codex binary/model and MCP tools are used in all three conditions.
Tokens are checked at native usage notifications, not estimated from text.
One response may cross the threshold before its usage is reported; that
overshoot and any already-running tool are retained, never called a hard cap.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time


TOKEN_BUDGET = 300000
EXPECTED_TOOLS = {'describe_task', 'execute_plan', 'list_candidates', 'finish'}


def now():
    return datetime.now(timezone.utc).isoformat()


def normalized_item(item):
    kind = item.get('type')
    if kind == 'mcpToolCall':
        return dict(item, type='mcp_tool_call')
    if kind == 'agentMessage':
        return dict(item, type='agent_message')
    if kind == 'reasoning':
        return dict(item)
    if kind == 'userMessage':
        return None
    # Preserve unexpected tool kinds for the independent audit, never omit them.
    return dict(item)


def usage_fields(total):
    names = {'input_tokens': 'inputTokens', 'cached_input_tokens': 'cachedInputTokens',
             'output_tokens': 'outputTokens', 'reasoning_output_tokens': 'reasoningOutputTokens'}
    if not isinstance(total, dict):
        raise ValueError('missing native token usage')
    result = {key: total.get(native) for key, native in names.items()}
    if any(type(result[key]) is not int or result[key] < 0
           for key in ('input_tokens', 'cached_input_tokens', 'output_tokens')):
        raise ValueError('invalid native token counters')
    if result['cached_input_tokens'] > result['input_tokens']:
        raise ValueError('cached input is not a subset of input')
    result['total_tokens'] = result['input_tokens'] + result['output_tokens']
    return result


def appserver_command(run_dir, model):
    from cakev_agent.launch import codex_command
    original = codex_command(Path(run_dir), model, '',
        server=[sys.executable, '-m', 'cakev.filter_server', str(run_dir)])
    result = ['codex', 'app-server', '--listen', 'stdio://']
    # Carry exactly the existing MCP/runtime settings and disabled builtin tools.
    for index, item in enumerate(original[:-1]):
        if item in ('-c', '--disable'):
            result.extend([item, original[index + 1]])
    return result


def configuration_isolation(run_dir):
    """The disposable runtime must have no inherited configuration/instructions.

    App Server lacks exec's ignore-user-config switch. Fail closed instead of
    moving auth, changing CODEX_HOME, or silently merging unrelated MCP servers.
    No credential file or contents of unrelated settings are read.
    """
    config_root = Path(os.environ.get('CODEX_HOME', str(Path.home()/'.codex'))).resolve()
    paths = {config_root/'config.toml', config_root/'AGENTS.md', config_root/'AGENTS.override.md',
             Path('/etc/codex/config.toml'), Path('/etc/codex/managed_config.toml')}
    public = (Path(run_dir)/'public').resolve()
    for parent in (public, *public.parents):
        paths.update((parent/'.codex/config.toml', parent/'AGENTS.md', parent/'AGENTS.override.md'))
    checks = [dict(path=str(p), exists=p.exists()) for p in sorted(paths, key=str)]
    result = dict(schema='cakev.clean-config-check/v1', checked_utc=now(),
        checks=checks, passed=not any(row['exists'] for row in checks))
    (Path(run_dir)/'transcript/config_isolation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    if not result['passed']:
        raise ValueError('Fresh experimental runtime contains inherited configuration or instructions')
    return result


def validate_inventory(result):
    servers = result.get('data', [])
    if result.get('nextCursor') or len(servers)!=1 or servers[0].get('name')!='cakev':
        raise ValueError('MCP inventory is not exactly the experimental cakev server')
    tools = servers[0].get('tools', {})
    names = {tool.get('name', key) for key,tool in tools.items()}
    if names != EXPECTED_TOOLS or servers[0].get('toolsError'):
        raise ValueError('Experimental MCP inventory differs from the frozen four tools')
    if servers[0].get('resources') or servers[0].get('resourceTemplates'):
        raise ValueError('Unexpected MCP resources in experimental inventory')
    return sorted(names)


def run_agent(run_dir, model, prompt, *, timeout=900, token_budget=TOKEN_BUDGET):
    run_dir = Path(run_dir).resolve()
    folder = run_dir / 'transcript'
    folder.mkdir(parents=True, exist_ok=True)
    command = appserver_command(run_dir, model)
    (folder / 'command.json').write_text(json.dumps(command, indent=2), encoding='utf-8')
    started = time.monotonic()
    meta = dict(schema='cakev.filter-agent-process/v1', harness='codex-app-server-stdio',
        command=command, requested_model=model, started_utc=now(), timeout_s=timeout,
        token_budget=token_budget, token_budget_unit='input_tokens_plus_output_tokens_including_cached_input',
        token_budget_enforcement='interrupt_on_native_usage_update', token_budget_exhausted=False,
        token_overshoot=0, usage=None, usage_updates=0, state='starting', exit_code=None,
        timeout=False, error=None, thread_id=None, turn_id=None, turn_status=None)
    messages = queue.Queue()
    process = None
    last_usage = None
    interrupted_at = None
    normalized_final = False

    def save():
        meta['wall_s'] = time.monotonic() - started
        (folder / 'agent-process.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    def kill_owned():
        if process is None:
            return
        if os.name == 'posix':
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.kill()
        process.wait(timeout=15)

    save()
    with (folder / 'stderr.txt').open('wb') as stderr, \
            (folder / 'appserver.jsonl').open('x', encoding='utf-8') as raw, \
            (folder / 'requests.jsonl').open('x', encoding='utf-8') as requests, \
            (folder / 'agent.jsonl').open('x', encoding='utf-8') as normalized:
        def record(stream, value):
            stream.write(json.dumps(value, ensure_ascii=False) + '\n')
            stream.flush()

        def send(value):
            record(requests, value)
            process.stdin.write((json.dumps(value) + '\n').encode())
            process.stdin.flush()

        def read_stdout():
            try:
                for line in process.stdout:
                    messages.put(line)
            finally:
                messages.put(None)

        def stop(reason):
            nonlocal interrupted_at
            if interrupted_at is not None:
                return
            interrupted_at = time.monotonic()
            stop_data = dict(schema='cakev.external-budget-stop/v1', reason=reason,
                observed_utc=now(), usage=meta['usage'], threshold=token_budget,
                token_budget=token_budget, token_overshoot=meta['token_overshoot'],
                event_sequence=meta.get('native_events', 0))
            stop_path = run_dir / 'private/external_budget_stop.json'
            temporary = stop_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(stop_data, indent=2), encoding='utf-8')
            temporary.replace(stop_path)
            if meta['thread_id'] and meta['turn_id']:
                send(dict(id=90, method='turn/interrupt', params=dict(
                    threadId=meta['thread_id'], turnId=meta['turn_id'])))

        try:
            configuration_isolation(run_dir)
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=stderr, start_new_session=os.name == 'posix')
            meta.update(state='running', pid=process.pid)
            threading.Thread(target=read_stdout, daemon=True).start()
            send(dict(id=0, method='initialize', params=dict(clientInfo=dict(
                name='cakev_course_experiment', title='CAKE-V filter ablation', version='1.0'),
                capabilities=dict(experimentalApi=True))))
            while True:
                elapsed = time.monotonic() - started
                if elapsed >= timeout:
                    meta['timeout'] = True
                    stop('wall_time_budget_exhausted')
                if interrupted_at is not None and time.monotonic() - interrupted_at > 10:
                    break
                try:
                    line = messages.get(timeout=0.25)
                except queue.Empty:
                    continue
                if line is None:
                    break
                message = json.loads(line)
                record(raw, message)
                meta['native_events'] = meta.get('native_events', 0) + 1
                if message.get('error') and 'id' in message:
                    raise RuntimeError('App Server request failed: ' + json.dumps(message['error']))
                method, params = message.get('method'), message.get('params') or {}
                if message.get('id') == 0 and 'result' in message:
                    send(dict(method='initialized', params={}))
                    send(dict(id=1, method='thread/start', params=dict(model=model,
                        cwd=str(run_dir / 'public'), approvalPolicy='never', sandbox='read-only',
                        ephemeral=True, developerInstructions='Use only the cakev MCP tools. '
                        'Do not use filesystem, shell, browser, delegation or any other tools.')))
                elif message.get('id') == 1 and 'result' in message:
                    meta['thread_id'] = message['result']['thread']['id']
                    meta['thread_start_model'] = message['result'].get('model')
                    record(normalized, dict(type='thread.started', thread_id=meta['thread_id']))
                    send(dict(id=3, method='mcpServerStatus/list', params=dict(
                        threadId=meta['thread_id'], detail='full', limit=100)))
                elif message.get('id') == 3 and 'result' in message:
                    inventory = message['result']
                    (folder/'mcp_inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
                    meta['mcp_tools'] = validate_inventory(inventory)
                    send(dict(id=2, method='turn/start', params=dict(threadId=meta['thread_id'],
                        input=[dict(type='text', text=prompt)])))
                elif message.get('id') == 2 and 'result' in message:
                    meta['turn_id'] = message['result']['turn']['id']
                elif method == 'turn/started':
                    meta['turn_id'] = params['turn']['id']
                    record(normalized, dict(type='turn.started'))
                elif method == 'thread/tokenUsage/updated':
                    total = params['tokenUsage']['total']
                    last_usage = usage_fields(total)
                    meta['usage'], meta['usage_updates'] = last_usage, meta['usage_updates'] + 1
                    used = last_usage['input_tokens'] + last_usage['output_tokens']
                    meta['token_overshoot'] = max(0, used-token_budget)
                    if used >= token_budget:
                        meta['token_budget_exhausted'] = True
                        stop('token_budget_exhausted')
                elif method in ('item/started', 'item/completed'):
                    item = normalized_item(params['item'])
                    if item is not None:
                        record(normalized, dict(type=method.replace('/', '.'), item=item))
                elif method == 'turn/completed':
                    meta['turn_status'] = params['turn']['status']
                    meta['turn_error'] = params['turn'].get('error')
                    if last_usage is not None:
                        record(normalized, dict(type='turn.completed', usage=last_usage,
                            native_turn_status=meta['turn_status']))
                        normalized_final = True
                    break
                elif 'id' in message and method:
                    # No approval/elicitation or dynamic tool is part of this protocol.
                    send(dict(id=message['id'], error=dict(code=-32601,
                        message='No interactive requests are authorized by this experiment harness')))
                    meta.setdefault('unexpected_server_requests', []).append(method)
                save()
            meta.update(state='finished', exit_code=0 if meta['turn_status']=='completed' else 1)
            if last_usage is None:
                meta['error'] = 'No native token usage was reported; usage remains unknown'
        except BaseException as error:
            meta.update(state='error', error=repr(error), exit_code=1)
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
        finally:
            if last_usage is not None and not normalized_final:
                record(normalized, dict(type='turn.completed', usage=last_usage,
                    native_turn_status=meta['turn_status'] or 'interrupted'))
            kill_owned()
            meta['finished_utc'] = now()
            save()
    return meta
