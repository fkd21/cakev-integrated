# Executable-diagnostic repair: prospective three-condition course experiment

Design date: December 7, 2026 (America/Chicago). Preserve every earlier study,
raw artifact and report revision. This experiment concerns local kernel-code
debugging. It introduces a source-witness mechanism, not a new model or a claim
of general program verification.

## Development gate before new model sessions

Development uses the previously observed six-structure, 96-node domain and
original 72-session histories. They are not held-out data. An independent CPU
audit must verify the original raw preflight, compare source-event reconstruction
and witness replay with an independent enumerator, and satisfy all of:

* No verified correct endpoint is excluded by a replayed witness.
* Candidate-budget repair paths remain available, including necessary still-bad
  prefixes and historically evaluated parents/attempted nodes.
* At least one actual applicable diagnostic strictly reduces possible repair
  endpoints. Unknown and ambiguous mappings abstain.
* The shared planner preserves intermediate-prefix options, correctly accounts
  for inspections, and keeps the tile-loop guard-before-stride path.

The audit's complete report and source hashes are frozen with the new run.
Endpoint shrink is mechanism evidence only, not an observed online search saving.
If this development gate fails, retain the failure and do not launch a new model
matrix. No correctness label or shortest-path table is accessible to the agent,
planner, source provider or executable-witness code.

## New structures and fixed matrix

Each task has four binary parameters (16 nodes), N=127 FP32 elements, one
128-thread CTA and vector width one. A baseline store writes each valid output;
additional source structures may introduce overlapping writes or bounds faults.
All source choices are public. New structures were fixed from source reasoning
before their GPU/agent outcomes, not selected based on diagnostic advantage.

| Task | Operation | Parameters | Prescribed seed |
| --- | --- | --- | --- |
| halo_handoff | add | left_shift=0/1, right_shift=0/1, tile=16/32, guard=lt/le | 1,1,32,le |
| bitclear_pass | multiply | low_mask=0/1, high_mask=0/2, reverse_order=false/true, guard=lt/le | 1,2,false,le |
| mirrored_branches | add | reflect_low=false/true, reflect_high=false/true, pivot=63/64, guard=lt/le | true,true,64,lt |

These use boundary handoff, conditional bit-clearing passes and mirrored branch
stores. The anticipated shortest repair distances are three, three and two
edits, subject to real exhaustive preflight. The mirrored task can produce
multiple source conflicts for a reported thread pair; it is retained as an
applicability limitation rather than modified to favor the mechanism.

Technical preflight evaluates all 48 nodes with the actual compiler, GPU numeric
tests and Volta. Each seed must be an observed fault and have a verified repair
reachable within four screened edits. Unknown/unsupported/tool error is not an
observed fault. Preserve unsuccessful preflights and all technical revisions.
Do not tune tasks from online model outcomes. Structural holdout means these
templates were not used to develop the replay algorithm; their fixed shapes,
pointwise operations and fault classes remain narrow.

Conditions are B, C_text and C_exec. Each task-condition receives three fresh
sessions: 3 tasks x 3 conditions x 3 repeats = 27 scheduled sessions, 9 per
condition. Rotate order within task/repeat blocks. Use requested gpt-6-luna,
Codex CLI 0.174.0 and a T4 sm_75 runtime. At the user's explicit December 7
request, repeat the same complete 27-session matrix separately on A100 sm_80
if an actual A100 is allocated. Each hardware receives its own exhaustive
48-node preflight, source freeze, run directory and evidence archive. Confirm
the actual GPU name and compute capability; a fallback device is not an A100
experiment. Do not pool hardware outcomes or timings. Identical source-level
tasks may compile to different PTX or yield different verifier witnesses;
report those differences. An unavailable A100 or failed technical preflight
is retained as an availability/compatibility limitation, not a model failure.
Sampling RNG is not controlled; report
observed model metadata separately if provided. The matrix runs once; unsuccessful,
interrupted and invalid sessions are retained without replacement.

## Shared controller and feedback contrast

All groups use the same five tools: describe_task, plan_candidates, execute_plan,
list_candidates and finish. The first execute_plan uses null parent and an empty
edit list to evaluate the prescribed seed. Later calls select any fully evaluated
parent and one or two one-field edits. Each prefix is separately charged, screened
and fully evaluated before its child can execute. A sequence stops immediately
on a bounds block, execution error, exhausted execution resources or the first
verified repair. Numerical/verifier rejection alone may be an expected prefix,
so it does not prohibit the second planned edit. This is fixed short-plan
execution, not an unrecorded model decision between steps.

The planner previews the same one/two-edit neighborhood for all groups. It uses
public source bounds, never preflight outcome labels. Previews do not create
evaluated parents. Agents can select menu edits or submit legal edits directly;
unchecked options are not semantically rejected. Plans expose concise edits and
candidate-scoped evidence instead of mandatory narrative or two alternatives.

B sees only verifier gate passed/rejected. C_text and C_exec see identical
actual verifier verdicts and diagnostic text, with generic repair hints removed.
Only C_exec reconstructs and replays supported source witnesses automatically.
Numerical/compiler feedback and bounds screening are shared. Thus C_exec versus
C_text is the primary comparison for executable use of diagnostics; B is the
gate-only baseline. Planning capability itself is not exclusive to C_exec.

## Witness semantics and scope

A source event is identified by source site, dynamic semantic instance, thread,
buffer and read/write kind. Its relative FP32 index may change under edits.
The source provider commits the rendered source, shape, launch and buffer
contract, and requires complete events, disjoint buffers and no synchronization.
It is an explicit model of these bounded templates, not a general CUDA analyzer.

Only an actual diagnostic attached to its actual source candidate can create a
constraint. A unique legal source conflict matching the reported actors is
source_reconstructed, not an exact PTX-to-source mapping. Absolute addresses and
old PTX PCs are provenance, not stable event identities. Ambiguous identity,
unsupported models and incompatible contracts produce unknown. A race witness
with unresolved out-of-bounds events on the reported actors also abstains.

Replay returns persists, cleared or unknown for that specific witness. Cleared
does not prove equivalence, coverage, race freedom or absence of other faults.
Persistent endpoints are removed from the possible-repair menu but retained as
intermediate-prefix plans while an additional attempt remains. A two-step repair
plan may begin with a persistent witness. Direct legal submission remains possible.
Actual numeric testing and Volta remain the only route to acceptance.

## Budgets, caching and stopping

Every condition has at most five charged candidate attempts including the seed,
24 charged tool calls, 64 source inspections, 128 individually charged witness
replays and 900 seconds. Each newly executed prefix consumes an attempt before
its selected bounds screen. Two edits never count as one attempt. A previously
fully evaluated program returns its cached feedback without another attempt;
a blocked parent-child edge is cached only for that parent. Retrying the same
program from a different parent after blocking costs another attempt. Therefore
charged attempts and unique program identities are separately reported.

One candidate bounds computation, one source-witness extraction, or one
candidate inspection against the current witness set costs one source inspection.
The last also charges each individual replay against the 128 cap. Multi-candidate
planner calls charge each inspected node separately. Costs are persisted before
work; interrupted reservations remain charged and unknown completed work is not
invented. Track extraction/replay event counts, elapsed CPU time and cache hits.
Same-candidate/witness-set reuse is cached; new evidence changes the cache key.

The selected-only bounds rule rejects newly introduced definite out-of-bounds
events relative to the evaluated parent. Keys are source site, dynamic instance,
buffer, access kind and index, excluding thread. Existing violations may remain
while another fault is repaired. The seed records the screen but bypasses its
block. A blocked proposal is not a fully evaluated parent. Bounds checks do not
establish numerical coverage or race freedom. Mandatory selected checks also
use the source-inspection budget; precomputed cached bounds can be reused.

The first numeric pass and actual verifier equivalence durably commit selection
and prohibit more search. No kernel latency is measured or optimized here.
finish acknowledges selection, or records null only when an attempt/tool/time/
inspection/replay cap is exhausted. Early voluntary abandonment is incomplete.
Atomic checkpoints own the records; readable ledgers are projections. Keep
private verifier details out of public gate-only responses and selections.
If a process stops after committing a GPU result but before completing its
automatic source analysis, preserve that session as interrupted and do not
resume it, rerun the GPU result, or replace it with another model session.

## Outcomes and interpretation

Report scheduled, observed, protocol-valid and repaired sessions separately.
Primary outcomes are verified repair rate, discovery by charged attempt and
post-seed search score (observed attempts for success, penalty four for failure).
An early resource stop does not fabricate four actual attempts. Include actual
attempts, unique candidates, GPU/full pipeline evaluations, verifier calls, source
inspections, witness extractions/replays, model calls/tokens, cache hits and time.
Token use missing from service interruptions remains unknown, not zero.

Report per-witness and per-plan endpoint shrink, unknown fraction, preserved
prefixes and actual diagnostic exposure. Filtering terminal hypotheses is not
the same as eliminating program nodes from the entire repair graph. Reduced GPU
calls alone can reflect moving work to CPU checks; reductions in submitted
candidates must be accompanied by internal inspection and end-to-end costs.

Use matching task/repeat complete pairs for C_exec minus C_text and C_exec minus
B, without silently dropping invalid cells or claiming shared model randomness.
Three repetitions do not add fault families. With only three structures this
remains descriptive. Preserve a negative result if constraints do not reduce
search or if their overhead outweighs savings. Earlier timing, admission and
repair studies remain separate; this study does not establish kernel speedup.

Freeze implementation, protocol, development gate, environment and preflight
hashes before model execution. Preserve all public tool responses, private
charges/checkpoints, compiler/PTX/numeric/Volta artifacts, CLI events and source
snapshots. Independently reconstruct legality, costs, feedback visibility,
selection and outcomes. No online model or GPU runs are added by local audit.

## December 7, 2026 addendum: optional independent L4 replication

After the completed T4 experiment and an unsuccessful A100 allocation, the user
requested another A100 attempt or another available GPU. This addendum permits
one independent L4 replication if an actual NVIDIA L4 is allocated. It is a
hardware-support extension registered after the T4 results, not an additional
condition or a change to the repair algorithm. The original T4 source archive,
protocol, raw results and reports remain preserved unchanged.

Bind the L4 profile to target sm_89, compute capability 8.9 and an actual device
name of L4 or NVIDIA L4 (case-insensitive). A different device, including L40,
T4, A100 or a CPU fallback, must not be labeled L4. Keep the compiler and Volta
commits pinned. Preserve a new source package and its exact delta from the T4
source freeze before any L4 model sessions; use a new evidence root and archive.

The three tasks, source-event semantics, seeds, prompts, B/C_text/C_exec feedback,
shared planner, source inspections, cache rules, two-step execution, early stop
and all five caps remain unchanged: 5 candidate attempts, 24 charged tool calls,
64 source inspections, 128 witness replays and 900 seconds. Require a fresh real
48-node numerical/Volta preflight on L4 before the same 27 scheduled sessions.
The original passed 96-node development gate may be reused only while every
source hash it binds remains exactly unchanged; new controller/hardware checks
are validated separately and included in the new full-source freeze.

Do not choose tasks from L4 preflight or model outcomes. Preserve a failed or
unresolved technical preflight and do not launch its model matrix. Preserve all
attempted model sessions without retry or replacement. Analyze each hardware
separately with its own actual labels, PTX, witnesses and costs; no T4 outcomes
or timing values substitute for L4 observations. An unavailable L4 remains an
allocation limitation, with no simulated or CPU-fallback experiment.
