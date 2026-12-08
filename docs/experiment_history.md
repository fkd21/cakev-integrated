# CAKE-V integrated submission

This directory combines the three local repositories. Original checkouts are untouched.
Exact input commits are in `SOURCES.json`. The T4 (`sm_75`) development pilot completed
on 2026-12-03 America/Chicago: 378 paired candidate records across add/mul and A/B/C.
The full project tests (66), parser tests (14), and four real GPU/Volta smoke candidates
passed. See `VALIDATION.md` and `results/t4_pilot_20261203/` for the actual evidence.

On 2026-12-04, the T4 real-agent workflow also completed with Codex CLI 0.174.0 and
requested model `gpt-6-luna`: one 4-candidate smoke plus all six adaptive A/B/C runs.
The seven runs evaluated 29 candidates and committed seven correct final selections.
All submitted candidates were equivalent, so this small pilot establishes workflow
completion, not a benefit from diagnostic feedback. See `results/t4_agent_20261204/`.

A separate seeded repair round on the same date completed all 12 planned T4 sessions
with `gpt-6-luna`, evaluating 37 candidates. A repaired and selected correctly in 0/4
sessions; B and C each did so in 4/4, all on the first post-seed proposal. This demonstrates
recovery after real verifier rejection in the bounded recipe space, with no observed
C-over-B advantage in repair attempts. The full 700-file archive and 108 compiler-cache
files passed download verification and independent re-audit. See
`results/t4_repair_20261204/artifacts/report/repair_report.md`, `VALIDATION.md`, and
`results/t4_repair_20261204/figures/repair_trajectories.pdf`.

## Packages

* `cakev`: compiler, bounded rewrites, numeric tests, timing and A/B/C loop (Kaidi).
* `cakev_verify`: real Volta adapter and diagnostics (Lusen), renamed to avoid collisions.
* `cakev_agent`: MCP agent scaffold and schedule search (Yuchen), renamed to avoid collisions.
* `cakev.agent_server`: integrated MCP tools exposing bounded rewrites and redacted feedback.
* `upstream`: team tests, scripts and documentation, with Python package imports renamed.

## Setup (Linux / Colab GPU)

Use the self-contained `CAKEV_integrated_colab.ipynb`, or install CUDA/nvcc, Rust cargo,
build-essential, m4 and libz3-dev, then run:

```bash
bash tools/setup_linux.sh
source env.sh
python -m pytest tests -q
python -m pytest upstream/verifier/tests/test_parse.py -q
```

Python >=3.11 is required. Existing CUDA-enabled torch is used. Setup downloads the exact
cake-ir and Volta commits. GPU, nvcc, network access and a working Volta build are prerequisites.
Setup and the real Volta build were executed successfully on the Colab T4 runtime.
A100/L4 execution remains pending.

For the explicitly separate T4 development configuration, use
`CAKEV_integrated_T4_colab.ipynb` (regenerate with `python tools/build_delivery.py --t4`).
It requires `sm_75`, uses separate output directories, and runs a four-candidate real
smoke before the pilot. The default notebook retains its A100/L4 target whitelist.

The notebook creates a fresh `results/evidence/<attempt>/` directory with setup/test
logs, toolchain versions and an embedded source snapshot. Pilot outputs use a unique
`results/pilot-<attempt>/` directory. Run the final save cell even after a failed stage;
it preserves partial attempts and writes a SHA-256 manifest. `completeness.json` is
created only after all six arms contain 63 candidate records with paired streams.
An archive or a complete candidate count alone does not establish successful verification;
inspect verifier outcomes and tool errors as well.

## Experiment 1: paired fixed-pool gate comparison

```bash
python -m cakev.experiment --target sm_89 --seeds 1
# After inspecting the pilot logs, use a NEW output directory for five repeats:
python -m cakev.experiment --target sm_89 --seeds 5 --out results/fixed_pool_full
```

Use your GPU's target (e.g. sm_80 for A100, sm_89 for L4). This evaluates 63 candidates
per kernel/arm/repeat: 9 schedules times 7 reference/rewrite choices, on add and mul.
The order is paired across A/B/C. Random ordering is NOT an adaptive agent experiment;
B/C are expected to match. JSONL records contain real verifier outcomes, numeric results,
times and candidate provenance. No label oracle is used by these experiment entry points.

The correctness contract is N=127, with one CTA for every allowed schedule. Unmodified
Volta checks CTA 0 only. Multi-CTA contracts return unsupported rather than a false proof.
Reference and candidate launch dimensions are passed separately. These small-kernel
latencies are not evidence of a speedup on large workloads.

## Experiment 2: real agent A/B/C

Install and authenticate Codex CLI or Claude Code **on the GPU runtime** first. For Codex,
install the official CLI with `npm install -g @openai/codex`, then use the runtime terminal
for `codex login --device-auth`. Complete its official browser login separately; never put
tokens, login output or credentials in notebook cells or result archives. Check
`codex login status` before launching. The current small-budget configuration uses
`gpt-6-luna`; use a model available to the authenticated account.

Start with one C/add smoke run, then run A/B/C only after its launcher audit succeeds.
Each `--out` must be a new directory; preserve failed attempts and choose a different path
for a retry. The following example uses the T4 development target:

```bash
python -m cakev.agent_experiment --agent codex --model gpt-6-luna --target sm_75 --arms C --workloads f32_add --budget 4 --min-candidates 2 --max-tool-calls 20 --timeout 900 --repeats 1 --out results/agent-smoke-NEW_ATTEMPT
# Only after the smoke command and audit pass:
python -m cakev.agent_experiment --agent codex --model gpt-6-luna --target sm_75 --arms A B C --workloads f32_add f32_mul --budget 8 --min-candidates 2 --max-tool-calls 40 --timeout 900 --repeats 1 --out results/agent-abc-NEW_ATTEMPT
```

Use `sm_80` for A100 or `sm_89` for L4. The budget is a per-run maximum; the prompt asks the
agent to use it, and completion requires at least two distinct evaluated candidates.
The six A/B/C runs are adaptive, so their candidate streams need not match.

The launcher uses the integrated MCP server and its feedback schema. C receives real
verdicts and diagnostics, B only the gate decision, A neither. Private logs record evaluation
truth; MCP responses expose redacted feedback. Completion requires a successful CLI exit,
durable candidate and tool-call ledgers, and `finish` selecting an accepted candidate.
A missing or rejected selection stops the launcher before further runs. Restarting the
server retains candidate/tool budgets and rebuilds summaries; a completed selection is
immutable. CLI/model compatibility and authentication must be checked on the actual runtime.

Preserve `transcript/agent.jsonl` (including reported token usage), `stderr.txt`, exact command,
prompt, CLI version, process metadata, `private/tool_calls.jsonl`, candidates, selection,
summaries, audits, and compiler/verifier artifacts. Recheck downloaded evidence without
calling a model using `python -m cakev.agent_audit --results PATH_TO_ATTEMPT`.
Check original compiler/Volta artifacts with
`python tools/audit_agent_artifacts.py --results PATH_TO_AGENT_EVIDENCE`.
The audit also extracts reported usage and observed model metadata when the CLI provides them;
unreported values remain unknown. Attempt-level audits check the requested run matrix.
The generated notebook records commands with `EvidenceRun`, gates A/B/C on the smoke audit,
and saves referenced compiler cache entries, effective source and SHA-256 manifests.
Do not interpret an archive, a zero exit code alone, or a populated summary as a completed
agent loop. A single small-budget repeat is a workflow check, not evidence of learning gains.

## Seeded repair comparison

The `repair` profile evaluates twelve real agent sessions: add/mul times two starting
recipes (`dup_store_race`, `tail_overrun`) times A/B/C. Read
`tools/repair_protocol.md` before running. The starting proposal must be submitted by
the agent and consumes one of four candidate evaluations; subsequent proposals are
autonomous. The minimum is two completed candidates, with at most three post-seed
attempts. A sees no verifier feedback, B sees the gate, C also sees diagnostics.

```bash
python -m cakev.agent_experiment --agent codex --model gpt-6-luna --target sm_75 --profile repair --repair-cases dup_store_race tail_overrun --budget 4 --min-candidates 2 --max-tool-calls 20 --timeout 900 --repeats 1 --arms A B C --workloads f32_add f32_mul --out results/repair-NEW_ATTEMPT
python -m cakev.agent_audit --results results/repair-NEW_ATTEMPT
python tools/audit_agent_artifacts.py --results results/repair-NEW_ATTEMPT
python tools/summarize_repair_results.py --results results/repair-NEW_ATTEMPT --out results/repair-NEW_ATTEMPT/report
```

Unlike the smoke profile, repair preserves every scheduled session even if a session
is incomplete; the final launcher status is nonzero when protocol audits fail. No run
is automatically repeated. An explicit `finish(null)` after exhausting the candidate
budget with no accepted candidate records a valid unsuccessful outcome. A can also
validly finish with a numerically passing but incorrect candidate. Protocol completion,
observing a repair, and selecting a correct candidate are separate measures.

The generated T4 notebook includes an optional `RUN_REPAIR=False` cell. Preserve the source
snapshot, complete raw logs and all partial outcomes. `tools/package_agent_evidence.py`
packages one evidence root with referenced compiler cache and hashes;
`tools/verify_agent_download.py` checks the downloaded bundle and reruns all three
independent audits/reports. Raw Volta evidence must pass artifact audit as well as the
ledger-based report. A seeded, bounded recipe experiment is not unrestricted CUDA repair;
one repeat does not establish C-over-B superiority.

## Four-condition diagnostic feedback and repair-loop study

The separate `loop_repair` profile uses a three-store source template with six
binary parameters (64 nodes per kernel), N=127, and one 128-thread CTA. Every
post-seed candidate changes one parameter from an evaluated parent. Read
`tools/loop_repair_protocol.md` for the frozen design and evidence requirements.

| Condition | Verifier feedback | Proposal loop |
| --- | --- | --- |
| B_old | Acceptance gate only | One proposed candidate |
| C_old | Gate, actual diagnostics, task-matched hints | One proposed candidate |
| B_new | Acceptance gate only | Structured evidence state and two alternatives |
| C_new | Gate, actual diagnostics, task-matched hints | Structured evidence state and two alternatives |

Both C conditions receive the same hint policy. New-loop state summarizes only
feedback visible to that arm, retaining each observation's source candidate; an
old witness is **not rechecked** on a new candidate. After the seed, the agent
compares two legal alternatives and submits one. Only the selected candidate is
evaluated. The other receives no hidden numerical/verifier result and cannot
become a parent merely by being proposed.

The T4 matrix contains two kernels × two seeds × four conditions × three fresh
CLI sessions = 48 sessions. Every condition has five distinct evaluations
including the seed, at most 24 tool calls, and 900 seconds per session. Use Codex
CLI 0.174.0 with requested model `gpt-6-luna`; realized tokens and time are
reported separately. Final selection requires numerical pass and actual Volta
equivalence, then minimum observed median latency; exhausted sessions with no
accepted candidate finish with `null`.

Run from the installed Linux GPU checkout, using a new evidence root. Preflight
freezes sources, runs tests, evaluates all 128 kernel/node combinations, checks
the two seeds' observed shortest repair distances (three/four edits), and saves
4,000 same-budget offline random-search replays. Authenticate Codex on the GPU
runtime before the agents stage. The launcher preserves unsuccessful sessions
and prevents a replacement matrix in the same evidence root.

```bash
python tools/run_loop_repair_round.py --stage preflight --out results/loop-round-NEW
python tools/run_loop_repair_round.py --stage agents --out results/loop-round-NEW
python tools/run_loop_repair_round.py --stage collect --out results/loop-round-NEW --archive results/loop-round-NEW.zip
# On the receiving machine, use the archive SHA-256 printed by collection:
python tools/verify_loop_download.py --archive DOWNLOADED_ARCHIVE.zip --out-dir results/t4_loop_repair-NEW --sha256 ARCHIVE_SHA256
```

The download verifier checks archive/source integrity, all 48 sessions and raw
compiler/verifier evidence, then independently regenerates the report and random
trajectories. Random replays add no model sessions or GPU evaluations. Compare
diagnostic effects within the same loop and loop effects within the same feedback
policy; retain censored failures when reporting search cost.

Keep this study's source ZIP, evidence root, and report revision separate from
the earlier `t4_local_repair_20261205` experiment and its archived report. The
frozen `CAKEV_loop_repair_source_20261205.zip` remains the execution snapshot;
this README is usage documentation, not a record of completed agent outcomes.

## Diverse-structure repair and compact v2 controller

The December 5 follow-up implements six source structures: warp transpose,
vector tail, parity partition, paired ownership, shifted input indices, and a
tile loop. Each has four binary parameters, one seed, and one fixed add/multiply
operation. The 96-node preflight establishes minimum screened repair distances
of two or three edits. These are six structural tasks, not repetitions counted
as new bugs; N=127, 128 threads, and one CTA remain fixed.

`cakev.diverse_server` exposes B_simple/C_simple/B_v2/C_v2. The v2 controller
uses compact candidate-specific evidence, exact latest/parent observation
acknowledgment, short continue/backtrack/switch decisions, and an optional
persistent queue of up to eight plans. Only the selected proposal is screened
and evaluated. All four conditions share the bounds screen, five-attempt cap
including the seed, 24-call cap, 900-second cap, and automatic stopping at the
first numerically passing, verifier-equivalent repair. A blocked proposal costs
an attempt and cannot become a parent. C adds actual verifier diagnostics and
conservative source mappings to the feedback available to B. Read
`tools/diverse_protocol.md` for the frozen protocol and accounting rules.

The completed T4 matrix has 72 observed sessions (six tasks, four conditions,
three fresh repeats). There are 71 protocol-valid sessions: B_simple repairs
17/17 valid sessions, C_simple 16/18, and B_v2/C_v2 each 18/18. One B_simple
session ended in model-service rejection after its seed; its repair outcome
and token usage remain unknown. It is retained without replacement. All
archive integrity and reconstruction checks pass, while protocol completeness
remains false because of this session. This distinction also explains the
nonzero final verification exit status.

In 17 complete B pairs, v2 does not reduce average search attempts; C_v2 and
B_v2 also have equal average search cost. C_v2 repairs two more sessions than
C_simple, with higher token and wall-time costs. No session used the optional
plan queue, so this batch does not establish its benefit. The same-budget
offline random control repairs 708/6,000 trajectories using actual preflight
outcomes; it is not a measurement of online random-policy execution cost.
The runtime passed 473 project tests and 14 parser tests.

Use a new evidence directory for any future run on an installed Linux GPU
runtime. The completed study must not be overwritten or silently rerun:

```bash
python tools/run_diverse_round.py --stage preflight --out results/diverse-round-NEW
python tools/run_diverse_round.py --stage agents --out results/diverse-round-NEW
python tools/run_diverse_round.py --stage collect --out results/diverse-round-NEW --archive results/diverse-round-NEW.zip
python tools/verify_diverse_download.py --archive DOWNLOADED_ARCHIVE.zip --out-dir results/t4_diverse_repair-NEW --sha256 ARCHIVE_SHA256
```

See `results/t4_diverse_repair_20261205/README.md` for raw evidence and the
documented post-execution Windows artifact-resolution fix. The executed source
snapshot and all previous studies remain unchanged. `final_report/README.md`
contains the complete results, paired comparisons, limitations, and reproduction
instructions. The five-page report, source bundle, and delivery validation are
in `../output/pdf/`; the preceding report is preserved in
`../output/pdf/archive/before_diverse_repair_20261205/`.

## Experiment 3: original schedule/GEMM optimization

```bash
python -m cakev_agent.launch --agent codex --model YOUR_MODEL --arm A --workload f32_gemm --gpu torch --ptx nvcc --equivalence volta --target sm_89
```

Real PTX and Volta backends are now registered. Large GEMM is still multi-CTA and therefore
unproved by this integration; B/C fail closed. `f32_gemm_small`, `f32_add_small` and
`f32_mul_small` provide small-shape probes. Do not extrapolate their proofs to large shapes.
The original schedule-only backend cannot generate semantic mutations; use Experiment 2
to study diagnostic feedback on the bounded mutation space.

## Reporting

```bash
python tools/summarize_results.py --results results
```

Report fixed-pool and adaptive-agent experiments separately. The report separates agent
`smoke` and `abc` profiles, shows completed/attempted runs, and excludes incomplete attempts
from means. Observed partial candidate counts remain visible. Agent completion requires
both a passed run audit and `execution.completed=true`, with a completed selection retained.
Count unsupported/timeout/error
separately from detected bugs. Include selected-kernel correctness, completion rate, candidate
budget, model, repeats, GPU, toolchain and wall time. Timing repeats are not independent
new bug examples. Wrong-kernel labels refer to injected mutations; they do not establish
the prevalence of naturally generated agent bugs.

## Current validation and limitations

Local protocol/parser tests run without CUDA. Full compiler, GPU and agent tests require the
downloaded dependencies and the remote runtime; see `VALIDATION.md` for actual results.
The completed T4 fixed-pool pilot is one repeat at N=127, single CTA; it does not establish
adaptive-agent effectiveness, large-workload speedups, or A100/L4 compatibility.
GPU candidates currently execute in-process, inherited from the compiler module. An illegal
access can terminate a run; preserve partial logs and restart the runtime, and report it as
an execution failure. The pool contains potentially invalid memory accesses by design.
The agent process can restart its MCP server; candidate logs and budget recover from disk.
The final report should be recomputed from JSONL, not an in-memory summary after a restart.
