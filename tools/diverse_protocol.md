# Frozen diverse-structure repair experiment, version 1

This prospective course experiment develops a controller from the three recorded
B_new failures in the previous three-store study. All previous results and report
artifacts are retained. No agent outcomes on the six new tasks may be used to tune
this protocol or select tasks. GPU preflight establishes technical validity only;
failed technical preflights and any resulting revisions must be retained.

## Tasks and matrix

Six fixed source templates each have four binary source-visible parameters, one
seed, N=127, 128 threads, vector width 1, and one operation. This is six task
structures, not twelve independent bugs obtained by changing add to multiply.

| Task | Operation | Parameters (allowed values) | Seed |
|---|---|---|---|
| warp_transpose | add | warp_shift=4/5; warp_stride=3/4; read_basis=index/mapped; guard=lt/le | 4,3,mapped,le |
| vector_tail | multiply | active=31/32; stride=3/4; last_offset=2/3; guard=lt/le | 31,3,3,le |
| parity_partition | add | even_cut=126/127; odd_mod=2/4; odd_residue=0/1; guard=lt/le | 126,4,1,le |
| paired_ownership | multiply | owners=1/2; pair_stride=1/2; second_offset=0/1; guard=lt/le | 2,2,1,le |
| read_index | add | x_shift=0/1; y_shift=0/1; output_xor=0/1; guard=lt/le | 1,1,0,le |
| tile_loop | multiply | active=63/64; rounds=1/2; stride=63/64; guard=lt/le | 64,2,63,le |

Every post-seed candidate changes exactly one parameter of a fully evaluated
parent; branching from any such parent is allowed. All 96 nodes receive real
pipeline preflight. Each seed must be actually incorrect, not merely unknown,
unsupported, timed out, or a tool failure. Numeric failure is allowed and is
reported separately from numeric-pass/verifier-only faults. Each task must have a
numeric-pass, verifier-equivalent node reachable within four screened post-seed
edits. Distances and valid nodes are evaluator-only; agents cannot inspect them.

The four conditions are B_simple, C_simple, B_v2, C_v2. B reveals verifier gate
only; C reveals actual verdict, diagnostics, and source mapping with explicit
exact/conservative/unmapped confidence. Both C conditions use identical mapping.
No source mapping may infer a repair from preflight labels. Simple and v2 run on
the identical new task pool. Each task-condition has three fresh sessions, for
72 total (18 per condition). Condition order rotates within task/repeat blocks.
Model gpt-6-luna, codex-cli 0.174.0, target sm_75, actual Tesla T4. The complete
matrix runs once; unsuccessful or incomplete sessions are retained, not replaced.

## Common budget and stopping rule

All conditions have five distinct candidate attempts including the prescribed
seed, at most 24 charged MCP calls, and 900 seconds. A selected valid new node is
charged before its automatic bounds precheck. A blocked node consumes an attempt
and cannot be an evaluated parent. A duplicate consumes a tool call but no new
attempt. Its first result remains cached, including a blocked result; choosing
another parent does not rescreen the same node. Unselected hypotheses receive no
semantic precheck or execution.

The common precheck enumerates data-independent addresses against declared
buffer lengths. It only rejects newly introduced definite out-of-bounds accesses
relative to the selected fully evaluated parent, using source site, buffer,
access kind and index (not issuing thread) as the violation key. Existing bounds
faults can remain while another fault is repaired. Seed screening is recorded but
bypassed so the actual pipeline always evaluates the initial bug. The screen
neither checks ownership/races nor proves numerical or semantic equivalence.

The first numeric-pass and verifier-equivalent result automatically persists the
final selection. Further search is prohibited. finish is an idempotent
acknowledgment of this selection. Without success, finish(null) is permitted only
when an attempt/tool/time budget is exhausted; early abandonment is incomplete.
There is no latency optimization after repair. Selection and stopping use real
online feedback, never preflight correctness labels.

## v2 controller

The controller returns a compact evidence delta with candidate-specific
observations and explicit not-rechecked status for inherited facts. Each
non-seed submission must acknowledge the latest state revision, latest
observation, and selected evaluated parent's observation with exact IDs/status.
A continue/backtrack/switch decision and concise reason connect evidence to the
next action. This validates evidence references, not the truth of self-reported
reasoning. Rationales, hypotheses and decision reasons are capped at 240 chars.

An optional persistent queue retains up to eight pending alternatives with
parameters, evaluated parent, hypothesis, evidence references and lifecycle
status (pending/attempted/discarded). Attempted includes blocked or cached
attempts and does not assert GPU execution. Only a chosen node executes when its
screen permits it. The controller never requires two options
at every step and never treats an unselected plan as evidence. Full history is
available on demand. These features form one controller treatment; their
individual causal contributions are not separately identified.

## Random control and outcomes

Offline uniform-frontier random replay uses the same five attempts, prescribed
seed, adjacency, evaluated-parent rule, bounds screen and early stopping. It
samples an unattempted frontier node uniformly, uses the earliest eligible
evaluated parent for that node, and charges screen-blocked nodes without adding
them as parents. There are 1,000 trials per task (6,000 total), master seed
20261205. Real exhaustive preflight supplies outcomes; this is a search control,
not evidence of random-policy online model or GPU cost.

Primary outcomes: verified repair rate, success by attempt k, and post-seed
attempts to first repair with failures right-censored at four. Report restricted
mean attempts capped at four and successful-only means separately. Report excess
attempts above the evaluator-only minimum screened repair distance, and separate
numeric-visible from numeric-pass/verifier-only task strata. Repeats do not add
new independent tasks; six structures support descriptive, limited conclusions.

Resource outcomes separately count candidate attempts, full pipeline/GPU
evaluations, bounds prechecks and blocked attempts, verifier invocations, tool
calls, cache hits, input/cached/output tokens, wall time and precheck time. A
reduction in full evaluations with equal attempts is a prescreening benefit, not
proof that diagnosis reduced search. Compare C with B within each controller;
compare controllers within each feedback condition. Changes from prior task
pools cannot be attributed solely to the controller.

The exhaustive preflight warms the compiler cache for all candidate nodes before
model sessions. Full pipeline evaluations still perform the numerical execution
and, when numerics pass, verifier invocation. Report cache/service/order effects
as limits on interpreting observed session wall time; response-cache hits and
compiler-cache reuse are different mechanisms.

All raw records, public feedback, source, CLI transcripts and process metadata
are retained. Independent audits reconstruct identities, legal paths, charges,
bounds deltas, feedback visibility, stopping, selections and correctness from
raw evidence. Unknown results are not failures proven by the verifier. Publish
missing/invalid sessions and complete-case denominators explicitly. The final
report must preserve the earlier negative diagnostic/structured-loop results.
