# Executable filtering ablation: prospective protocol

Design date: December 7, 2026 (America/Chicago). This is a new implementation and
single 27-session matrix, not a rerun or replacement of any previous result.
The completed T4/L4 report, its full source tree and all three delivered files
are preserved under `output/pdf/archive/before_filter_ablation_20261207/` in the
workspace. Its SHA256 manifest is the preservation record; earlier archives
and raw studies remain unchanged.

Status: finalized prospective specification; actual preflight and online outcomes
remain unobserved. Source hashes and the actual allocated GPU are bound by the
preflight receipt before online launch. Native token enforcement and independent
audit use the exact event and interruption rules below. No experimental result
or successful hardware validation is presupposed.

## Question and primary contrast

Does executable use of actual verifier witnesses reduce expensive full
evaluations needed to find a verified repair when all conditions already have
the same automatic bounds preview, dependency plans and retained parents?

The conditions are `B_plan`, `C_text` and `C_filter`:

* `B_plan` receives numerical feedback and verifier passed/rejected gates,
  together with the common source-bounds/dependency menu.
* `C_text` additionally receives the actual verifier verdict and diagnostic
  text. Generic or task-specific repair hints are not added.
* `C_filter` receives the same diagnostic text as `C_text` and executable
  witness-based filtering of the same automatically generated menu. Its source
  extraction, replay, derived evidence and associated cost are the intervention.

The primary comparison is `C_filter` minus `C_text`. `B_plan` measures what the
shared capable planner can do with gate feedback. Actual internal work is
reported; a smaller displayed menu or fewer bounds-blocked proposals is not
itself evidence of fewer expensive evaluations. This ablation does not identify
the effect of an otherwise invisible filter independently of its derived public
evidence, nor establish a population-level or statistically significant effect.

## New tasks, exhaustive preflight and fixed matrix

Use three new source structures, one prescribed faulty seed per structure and
three repeats per condition: 3 tasks x 3 conditions x 3 repeats = 27 scheduled
sessions, nine per condition. New seeds in the old templates alone do not count
as structural holdout. Task identifiers, operations, complete parameter choices,
source templates, contract, source-event provider and seed values are fixed in
the new domain before inspecting online model results. Add their exact source
hashes to the freeze record. The approved registry has 63 nodes:

| Task | Operation and source structure | Choices | Seed | Nodes |
| --- | --- | --- | --- | ---: |
| `dispatch_scatter` | add; three-way residue destination dispatch | `d0,d1,d2` each in `{0,1,2}` | `1,2,0` | 27 |
| `packet_sweep` | multiply; nested two-by-two packet sweep | `row_step,col_step` each in `{0,1,2}`; `reverse_rows` Boolean | `1,2,false` | 18 |
| `epilogue_readback` | add; two volatile output readbacks after own write | `probe_a,probe_b` each in `{0,1,2}`; `reverse_probes` Boolean | `1,2,false` | 18 |

Source reasoning anticipates shortest repair distances 3/2/2, but actual GPU
preflight must establish them. All generated accesses are designed to remain
within indices 0 through 126; the independent enumerator must verify this for
all 63 nodes. Thus a successful full-evaluation comparison cannot be explained
by avoiding bounds blocks. Repeated packet events intentionally allow mapping
ambiguity, and readbacks introduce a read/write hazard whose actual PTX/verifier
support must pass preflight. Neither is removed merely for reducing applicability.

Exhaustively evaluate every registered node with the actual compiler, GPU
numerical tests and verifier. Preserve all raw records, CUDA/PTX, numerical and
verifier outputs, logs and technical failures. A seed must be actually incorrect,
not merely unresolved, and an actual verified repair must be reachable within
the primary evaluation budget under the common bounds/dependency rules. Report
numerically visible versus numerical-pass/formal-only faults separately if both
occur. Unsupported, timeout and infrastructure errors are not ground-truth bugs.
Do not replace a task because its observed diagnostic advantage is disappointing.

Before online execution, independently audit the exhaustive graph and source
witnesses: no verified correct terminal is excluded; budget-feasible repair
paths remain available, including required still-failing prefixes and previously
evaluated parents; unknown mappings remain eligible. Report the actual extent
of terminal contraction and abstention instead of assuming every task is
applicable. Include the historical prefix/dependency examples as regression
checks. A failed technical or semantic gate is retained and prevents launching
the matrix with that revision.

Private labels, correct-node sets, distances, complete graphs, development
oracles and preflight raw files stay outside model-visible work directories,
public tool schemas, prompts, menus and controller input state. Working-directory
placement alone is insufficient if the agent can traverse to those files;
filesystem/tool access must enforce the separation. Runtime source analysis
uses public templates and actual observed diagnostics, never the preflight
lookup table. Preserve model-access configuration for independent checking.

Run one complete matrix on the actual available GPU. A100 is not required.
Record actual device name, compute capability, compiler target and environment;
a fallback is named by its actual hardware. Use one device-specific preflight,
source freeze, run root and archive. Rotate the three condition orders within
task/repeat blocks, using the same requested model and inference configuration.
Matching task/repeat does not imply shared model randomness. Record observed
model metadata separately if the service supplies it. Do not pool historical
hardware outcomes or use them as substitutes for new observations.

## Common automatic controller

The profile is `filter_repair`. All conditions expose exactly four tools:
`describe_task`, `execute_plan(menu_revision, plan_id, rationale)`,
`list_candidates` and `finish`. There is no optional planner tool and no direct
edit submission that bypasses the displayed menu. A stale menu revision or
unknown plan ID is a normal invalid submission, not an implicit recomputation or
an extra full evaluation. Record its tool charge and rejection.

The prescribed seed receives one actual full evaluation. Its source-bounds
inspection is recorded but cannot block that initial evaluation. After every
failed full evaluation, the server automatically previews all feasible one- and
two-edit paths from every fully evaluated parent, reusing cached public bounds
checks. Each edge changes one permitted field. The common bounds check only
rejects a new definite access violation relative to that edge's parent; it does
not decide numerical coverage, equivalence or race freedom. Definite violations
already present in the parent may remain while another fault is repaired.
Source-event identity includes semantic instance where needed; the independent
audit must use the identical declared event-key contract.

Previously evaluated programs remain available as parents and are excluded as
terminal goals. Two-edit paths whose first step is already evaluated are
excluded as dominated by the one-edit path from that retained parent. Candidate
identity depends on code/contract/target, not rationale or parent. Deduplicate
endpoints after establishing path feasibility, preferring a bounds-checked path,
then choosing shortest path, then
earliest parent by first full-evaluation index, then stable field/value order.
All conditions use the same canonicalization. Record paths eliminated by bounds,
duplicate endpoints, prior evaluation and remaining budget separately from
witness filtering. Previewing a node never makes it an evaluated parent.

A selected two-edit plan is a commitment without an intervening model decision.
Each previously un-evaluated prefix is separately reserved, fully evaluated and
charged before the next edit. Defensive reuse of an already evaluated program
returns its recorded feedback without a new full-evaluation charge and is logged
as a cache hit. A numerical/verifier rejection alone does not stop an otherwise
permitted dependency sequence. Automatic refresh after a failed prefix is still
performed and charged, even inside a committed two-edit execution.

## Executable witness filtering and prefix preservation

Only an actual diagnostic tied to its source candidate can create a retained
witness. Use the supported, source-reconstructed event identity and explicit
contract assumptions. An ambiguous mapping or incompatible/unsupported contract
returns unknown. Absolute addresses and PTX PCs are provenance, not portable
source identities. The source provider and replay must not consult private
correctness labels. Gate-only responses must not leak hidden verifier kinds,
witnesses or private selection fields; the shared public bounds evidence is
distinct from a hidden verifier diagnosis.

`C_filter` automatically replays retained witnesses against each inspected,
deduplicated terminal endpoint. A persistent witness removes that endpoint from
possible repair goals. Unknown and cleared results remain eligible: cleared
means only that particular historical conflict is absent, never equivalence or
global race freedom. A persistent one-edit result remains available as an
explicit intermediate prefix when at least two full-evaluation entries remain.
Two-edit repair plans may therefore contain a persistent first prefix. Preserve
all historically evaluated parents; a newly observed fault must not erase useful
earlier edits or attach another candidate's status to them.

After evaluating a committed first prefix, refresh evidence and reassess the
second edit. Continue if it passes the common bounds rule and remains a possible
repair goal. If it is now persistent, it may continue only as an explicitly
recorded prefix while at least two full entries remain. A newly persistent
second terminal with only one entry remaining stops as `filtered_terminal`
without a GPU/full-evaluation charge. This is an actual filtering decision and
must be counted separately from a bounds block or a model-selected abandonment.
The menu revision, plan provenance, new witness IDs, prefix role, source costs
and stop reason must make this behavior independently reconstructable.

## Budgets and matched-resource interpretation

The common limits are five full pipeline entries including the seed, 24 charged
tool calls, 256 source inspections, 512 individual witness replays and 900 seconds
per scheduled session. The 256/512 limits are prospective configured values to
be asserted against the frozen launcher. They are equal caps, not equal realized
work. A full evaluation is an entry into the real compile/numerical/verifier
pipeline, reserved before execution; it is not a single CUDA launch. A pipeline
error or interrupted reservation is retained and not silently refunded.

Bounds-blocked previews, witness-filtered terminals and cached full results do
not consume the primary full-evaluation budget. They consume their applicable
tool/source/replay budgets and wall time. Count submitted plans, proposed edit
steps, distinct program identities, inspected endpoints, filtered goals, blocked
edges, cache reuse and actual full entries separately. A one- or two-edit menu
may inspect many hypothetical nodes; report and charge that internal work rather
than counting it as one cheap decision.

One newly computed bounds inspection, one source-witness extraction or one
candidate inspection against a witness set charges a source inspection. Each
individual replay also charges the replay cap. Cache keys bind full source
identity, contract and exact witness contents; new evidence changes the relevant
key. Bounds computations can be reused across parents, but whether an edge
introduces a regression is parent-relative. Persist reservations before work,
then completion records with actual event/replay counts and elapsed time.
Unknown completed work after interruption is not invented. Time for automatic
menus and between-prefix refresh belongs to the session, not unrecorded setup.

The common token threshold is 300,000 cumulative input plus output tokens.
Cached input is included in input and is not added again. The launcher uses
native Codex app-server `thread/tokenUsage/updated` notifications, preserving
all requests and native events. It interrupts at the first observed threshold
crossing, records that cumulative update and any overshoot, and prevents further
Pipeline reservations. This is an update-boundary threshold, not a hard per-token
cutoff. Native cumulative totals are not summed across updates. Actual input,
cached input, uncached input, output, reasoning output and model turns are
reported; absent usage is unknown, not zero. Equal caps do not imply equal use.

## Stopping, interruptions and audit records

The first numerical pass with actual verifier equivalence automatically commits
the selected repair durably and disables further search. Kernel timing and
latency optimization are disabled. `finish` is an idempotent acknowledgment;
without success, null is legal only after an explicitly recorded common resource
limit or a fully audited absence of available permitted plans. A voluntary early
exit or service rejection is incomplete, not a valid repair failure. Record the
precise no-plan reason; source-budget truncation must not be called an exhaustive
proof that no repair exists.

A proven native token-threshold crossing and matching interruption may finish as
`external_budget_exhausted` without a model `finish(null)` call, but only when all
committed tool calls, inspections and Pipeline entries are complete, there are
no running/interrupted ledgers or service errors, and no accepted row remains
unselected. A previously committed first verified repair stays a success.
A clean independently verified wall-time stop follows the same rule. No harness
selection or synthetic MCP acknowledgment is written. Interrupted in-flight work
is invalid and retained without replacement. Valid unsuccessful external stops
receive penalty four while retaining their actual full-evaluation counts.

Store scheduled-cell identity, source/protocol/preflight hashes and actual device
binding in each run. Atomic checkpoints own state; readable ledgers are checked
projections. Preserve full-evaluation reservations and completions, separate row
iterations, menu revisions and canonical paths, automatic refreshes, inspections,
individual replays, cache events, public responses, selection, CLI events,
actual token usage and every compiler/numeric/verifier artifact. A crash between
GPU completion and automatic evidence refresh is retained as interrupted unless
the explicitly tested transaction protocol can restore it without rerunning or
inventing work. No failed, invalid or interrupted scheduled session is replaced.

## Outcomes and report requirements

Report all 27 scheduled cells, observed sessions, protocol-valid sessions,
verified repairs and unknown outcomes. Preserve raw repair evidence even if a
session is otherwise invalid; do not silently reclassify it as a valid success.

The primary search quantity is full evaluations to first verified repair. Report
both total evaluations including the seed and post-seed values. The capped
post-seed score uses observed post-seed full evaluations for success and penalty
four for a valid unsuccessful session. This penalty is not four actual calls
when a tool/source/replay/time/token limit stops earlier. Report actual charges,
repair rate and the exhaustion reason alongside it; do not call this a
restricted-mean survival estimate if competing limits prevent observing the
full evaluation horizon. Discovery curves use full-evaluation budgets one to
five, with invalid/missing denominators explicit.

Use complete task/repeat pairs for the primary `C_filter - C_text` comparison and
secondary contrasts with `B_plan`; retain scheduled-denominator sensitivity for
invalid or missing cells. Separately report total source work, replay cost,
CPU elapsed time, tool calls, model turns/tokens, cache use and end-to-end wall
time. Decompose any attempt saving into actual fewer full evaluations versus
only avoided cheap blocks, redundant proposals or displayed-menu entries.

Report actual diagnostic exposure, reconstructed/unknown witnesses, automatic
menus, per-menu endpoint exposures before/after bounds and witness filtering,
preserved prefixes and actual executed dependency plans. Repeated menus are
repeated exposures, not globally distinct programs removed from the graph.
Successful traces, all failures and matched controls are retained. Internal
filter work can outweigh a full-evaluation saving; no general efficiency claim
is made solely from repair rate or endpoint contraction.

Freeze source, this completed protocol, task registry, inspection/token limits,
environment, independent offline gate and actual preflight before the matrix.
Local reconstruction verifies legality, canonicalization, resource charges,
feedback visibility, stopping and artifacts independently of controller output.
It adds no new model, GPU or verifier sessions. The manuscript is updated only
after actual evidence passes that audit, including negative or null outcomes.
