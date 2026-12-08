# Diagnostic feedback × repair loop experiment, version 1

This is a controlled, source-visible kernel-debugging experiment. Freeze this
protocol, the complete effective execution sources, the public task/prompt and
hint policies, and a successful real-GPU preflight before any model session.
Preserve all scheduled outcomes, including unsuccessful, invalid, interrupted,
and incomplete sessions. Do not replace unfavorable model runs.

## Questions and four conditions

The experiment crosses two feedback policies with two loop designs:

| Condition | Feedback | Loop |
| --- | --- | --- |
| B_old | Numerical results, timing, and verifier gate only | Existing single-proposal loop |
| C_old | The same gate plus actual verifier verdict/diagnostics and task-matched hints | Existing single-proposal loop |
| B_new | The same gate-only feedback as B_old | Structured evidence state and two-option comparison |
| C_new | The same diagnostic feedback as C_old | The same structured loop as B_new |

All four conditions use the same compiler, GPU/verifier pipeline, source domain,
starting nodes, permitted edits, acceptance rule, candidate/tool/time limits,
requested model, and final-selection rule. B and C both require a numerical
pass and actual Volta equivalence for admission. The old/new intervention is the
structured state and required comparison protocol, not an additional verifier,
model call, hidden search, or changed task-specific hint policy.

Compare C_old with B_old and C_new with B_new for the incremental diagnostic
effect. Compare B_new with B_old and C_new with C_old for the loop effect. The
difference between these contrasts describes their interaction. With three
sessions per cell, report observations and uncertainty without claiming a
general diagnostic or loop advantage from a favorable individual trajectory.

## Harder source-local task

Two kernels compute FP32 add or multiply over N=127 elements, using one CTA with
128 threads and vector width 1. `index = threadIdx.x`; each of the following
stores computes the prescribed operation at its own destination/input index:

```text
if index < cut0:
    store(index)
if index < cut1 and index + offset1 < 127:
    store(index + offset1)
if index < cut2 and index + offset2 GUARD 127:
    store(index + offset2)
```

The public domain is `cakev.hard-repair/v1`, with six binary parameters:

| Parameter | Values |
| --- | --- |
| cut0 | 42, 43 |
| cut1 | 42, 43 |
| offset1 | 41, 42 |
| offset2 | 83, 84 |
| cut2 | 43, 44 |
| guard | lt (`<`), le (`<=`) |

This gives 64 nodes per kernel. The agent sees the source template and every
allowed parameter value, but no correctness labels or preflight table. Preserve
all three stores and the fixed schedule. Identity replacement, extra statements,
old two-store parameters, and legacy rewrites are outside this task. A new node
must change exactly one parameter from a previously evaluated parent; branching
from any such parent is permitted.

In field order `(cut0, cut1, offset1, offset2, cut2, guard)`, the frozen seeds are:

- case_1: `(43, 43, 41, 84, 44, lt)`.
- case_2: `(43, 43, 41, 83, 44, lt)`.

The design expects minimum verified-repair distances of three and four edits,
respectively. These are preflight requirements to verify, not measured results
or an outcome oracle. Before any model session, compile and evaluate all 128
kernel/node combinations on the real GPU. Both seeds must pass numerical checks
and receive actual concrete verifier failures. Compute shortest legal paths to
observed numeric-pass/equivalent nodes separately for each kernel and confirm
distances three/four and reachability within the five-evaluation budget.

Do not silently change seeds or the domain after viewing agent outcomes. If
preflight fails a requirement, retain that failed attempt and revise/version the
protocol before a new preflight and before any model run. Numerical failures
are observed failures; unsupported, timeout, unknown, and infrastructure error
are unresolved and are never counted as diagnosed bugs or verified repairs.

## Common diagnostic policy

Both C conditions use the same frozen `three_store_v1` task-matched hint policy.
It derives public hints from the candidate's actual diagnostic code and public
domain constraints. For example, a race can direct attention to store ranges,
cutoffs, and offsets, while noting that barrier insertion is unavailable.
It does not recommend a preflight-known successful node or query unvisited
candidates, shortest paths, future observations, or a correctness oracle.

Preserve original raw verifier output and diagnostics in private evidence.
The same public transformation replaces generic hint text for both C_old and
C_new while retaining the observed diagnostic identity/details. Record the
hint-policy identifier and effective source hash. The B conditions receive no
verifier verdict, diagnostic kind, witness, task-matched verifier hint, or
private diagnosis through state summaries, errors, historical listings, or
final-selection responses. Shared compiler and numerical diagnostics remain
available to every condition.

## Structured loop and one executed choice

The prescribed seed is submitted exactly, with no parent and `comparison=null`.
After seed feedback, each new-loop `submit_candidate` carries a comparison:

```text
comparison = {
  alternatives: [
    {parent_candidate_id, hard_repair, target, prediction, risk},
    {parent_candidate_id, hard_repair, target, prediction, risk}
  ],
  selected: 0 or 1,
  reason: explanation of the choice
}
```

There must be exactly two different code nodes. Each alternative names a parent
actually evaluated before this call and changes exactly one allowed parameter
from that parent. `target`, `prediction`, `risk`, and `reason` are the agent's
stated hypotheses/comparison, not observed facts or verified diagnoses. The
outer executable candidate and parent must agree with the selected alternative.
The comparison has exactly the keys shown; each text field is nonempty and at
most 1,000 characters, and `selected` is an integer index rather than a boolean.
The server validates both alternatives for domain/graph legality before launch,
but evaluates only the selected candidate. The unselected alternative receives
no numerical/verifier/timing result, is not added to the visited set, is not a
legal parent solely because it was proposed, and cannot count as a discovery.

All four conditions share duplicate semantics: a legal revisit reuses the saved
candidate result, consuming a tool call but no new candidate evaluation. A
new-loop comparison may therefore contain a visited node. Its two alternatives
must still be distinct and individually legal from already evaluated parents.
The structured comparison adds no separate model invocation or MCP call. Count
recorded alternative-plan objects separately from executed evaluations; such
counts describe the visible schema, not the model's unobserved reasoning.

New-loop evidence state is generated by the server solely from arm-visible
feedback, not supplied as authoritative observations by the model. Immutable
observations retain their source candidate ID. Their applicability is
`observed_on_current` only for that candidate when it is current, otherwise
`not_rechecked`. This relative view does not change the original observation.
A historical successful candidate establishes its own contract verification,
not the current candidate's. Current contract verification requires the current
candidate's public numerical pass and passed verification gate. In B_new, the
gate implies admission without revealing the private verifier kind.

A new diagnostic kind does not certify that a previously reported fault is
absent, even for a child of that earlier candidate. Do not mechanically recheck
old witnesses, synthesize property proofs, propagate a global resolved status,
or screen unvisited nodes for free. Model predictions remain labeled hypotheses.
Revisiting a candidate makes its returned saved feedback current; restart must
preserve both immutable observations and the actual current-candidate identity.

## Matrix, budget, and final selection

On T4 (`sm_75`), run two kernels × two seeds × four conditions × three fresh CLI
sessions = 48 scheduled sessions. Request Codex model `gpt-6-luna` using CLI
0.174.0. Freeze the full matrix and rotate the four-condition order across the
12 workload/seed/repeat blocks so each condition occupies every position equally
often. Fresh sessions are repetitions; no controlled model sampling seed is
claimed. Keep any additional hardware study separate and preflight its full
domain independently.

Each session must complete exactly five distinct candidate evaluations,
including the seed, within 24 MCP calls and 900 seconds. Invalid arguments or
comparisons consume a tool call but no candidate evaluation. A launched evaluation
remains charged if it fails or is interrupted. Durable ledgers must record the
comparison, selection, public response, and charges before/after execution so
restart cannot erase cost or evaluate both alternatives unnoticed.

After five evaluations, select the accepted candidate with minimum observed
median latency; exact ties choose the earliest evaluated candidate. If none is
accepted, `finish(null)` records a valid unsuccessful outcome. Completion,
discovery of a verified repair, and actual final correctness are separate.
Preserve every scheduled session; no automatic model retry or result replacement
is allowed. Equal budgets refer to evaluations, tool-call cap, and timeout, not
equal realized tokens or reasoning effort. Report actual input/cached/output
tokens, calls, and session time, including recorded costs of partial sessions.

## Same-budget random control

Use the new domain's frozen real-GPU preflight, not the preceding two-store
experiment's outcomes. Starting at the same seed, uniformly sample a distinct
unvisited node from the deduplicated frontier adjacent to any visited node and
record its earliest visited adjacent parent. Proposals ignore all feedback.
Stop at five visited nodes. Save 1,000 reproducible trajectories per kernel/seed,
the master RNG seed and per-trial seeds, and complete paths. These 4,000 offline
replays add no GPU evaluations or model sessions.

R-V is the common control for all four gated conditions: admission requires a
numerical pass and actual Volta equivalence; final selection minimizes preflight
latency among admitted visited nodes, with visit-order tie breaking. Compare
discovery and evaluation cost, not replay runtime/tokens with real agents.

## Measurements and preservation

Primary endpoints are verified-repair discovery by total candidate budget
(including seed), actual final correctness, and charged new evaluations from
seed feedback to the first verified repair. Show each seed separately and report
complete/expected counts for every condition. An unsuccessful complete session
is censored at four new evaluations. Include success curves, censored counts,
and the restricted mean `E[min(T,4)]`; a successful-only mean cannot establish
better search when failure rates differ. Report missing/invalid outcomes rather
than silently dropping them. Report all four factorial contrasts, keeping old
and new task results separate.

Retain exact commands, prompts/tool schemas, stdout/stderr, full CLI JSONL,
requested and actually reported model metadata, every call/comparison/response,
candidate/selection ledgers, source/IR/CUDA/PTX, compiler manifests/cache entries,
raw adapter and Volta streams, numerical results, timings, runtime versions,
the executed notebook, and SHA-256 manifests. Freeze the compiler, verifier,
feedback/state logic, launcher, server, protocol, and analysis sources; exclude
authentication material. Independent audits must reconstruct legality, charges,
redaction, current-state applicability, one-selected-candidate execution,
completion, and actual selections from the saved records.

Preserve the completed three-arm local-repair report, its PDF/source archive,
figures, and original evidence as a separate prior experiment. Create a new
evidence root and versioned report/source output for this four-condition study.
Do not overwrite the preceding 36-session data or reinterpret its arms as the
new factorial conditions. Update the final report only after the new scheduled
matrix and independent evidence checks are complete, retaining failures and
limiting conclusions to the observed controlled debugging task.
