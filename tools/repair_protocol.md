# Frozen T4 repair protocol, version 1

This protocol is fixed before the new GPU experiment. One attempt contains 12
sessions: f32_add and f32_mul × dup_store_race and tail_overrun × A/B/C, one repeat.
Run the cases in this order: add/race, add/overrun, mul/race, mul/overrun. Within
those cases use arm orders ABC, BCA, CAB, ABC respectively. This reduces, but does
not eliminate, session-order and cache effects. Preserve every session; do not
replace unfavorable results with another model draw.

Use the existing logged-in Codex CLI, requested model gpt-6-luna, T4 target sm_75,
fixed shape N=127, candidate cap 4 including the seed, and minimum 2 evaluated
candidates. Record the actual tool-call cap and process timeout in attempt.json
and each run.json. The requested model is not an observed model identifier:
report CLI-echoed routing and token usage only when present.

Each case starts with threads=128, vector_width=1 and exactly its named rewrite.
The agent must call describe_task and submit this starting proposal itself. The
server checks the initial proposal, while later choices and the final accepted
selection remain the model's decisions. No model response or repair is scripted.
Use a shared neutral instruction to assess and improve the starting proposal;
do not tell arm A that this proposal is known to be incorrect. The shared seed
means a matched starting candidate, not a controlled LLM random seed.

The real GPU numeric test must pass the seed. Real Volta must diagnose race for
dup_store_race and out_of_bounds for tail_overrun. The first is overlapping writes
of equal values; the second relaxes index < N to index <= N. Their failure should
be observed from the executed verifier, never inferred solely from the rewrite
oracle. A receives numeric/timing feedback and no verifier result; its verifier
is a private shadow measurement. B receives the verifier gate only. C receives
the gate, verdict and diagnostics. B/C rejection is observed feedback; A's private
failure must not be described as an agent-visible validation rejection.

Save the frozen source/protocol hashes, attempt and run configurations, explicit
ordered expected_matrix, exact CLI command/version and process status, raw CLI
JSONL and stderr, every durable MCP call and response, every candidate ledger,
generated source/IR/PTX, compiler/numeric/Volta/timing logs and final selection.
Retain infrastructure failures, timeouts and partial attempts. An unfinished
model session is not silently filled in, retried or counted as a successful run.

## Independent report definitions

The reporter reads raw candidate/tool-call ledgers, selection, execution and CLI
transcript; summary.json and audit.json are not sources of success labels. It
emits all 12 expected cells, including missing cells. Duplicate or unexpected
cells are protocol errors. A cleanly terminated, fully evidenced session can be
protocol-complete without a repair; repair and selected correctness are separate
outcomes. A missing selection stays unknown and an absent successful finish is
incomplete. If no candidate is accepted after the full budget, a successful
finish(null) with outcome=no_accepted_candidate is a valid censored completion.
Every successful finish must agree with the selection file and candidate ledger.

The seed outcome records its numeric result, private actual verifier/verdict and
the exact verifier feedback visible to the arm. A repair is the first post-seed
candidate with a GPU numeric pass and real Volta equivalent. Record its zero-based
ledger iteration, completed post-seed candidate count, charged post-seed candidate
count, and elapsed seconds from the seed submit response to the repair submit
response. Charged counts include unsuccessful evaluations; completed ledger
iterations do not. Invalid or reversed timestamps remain null, never zero.

If no repair is observed, all repair-event values stay null and censored=true;
record the last observed candidate/time horizon separately. An absent session has
unknown outcomes, not a zero-cost success or a measured failure. Arm repair rates
show the eligible protocol-complete denominator, with censored sessions retained
as not repaired within the observed budget. Conditional repair-cost means show
their repaired-session sample size. Final correctness denominators include only
observed selections; missing selections are counted separately.

Report per-case/per-arm and aggregate whole-run tool calls, process wall time,
input/cached-input/output token counts. Cached input is part of input, not extra
input. Unknown token usage remains null and known-session denominators are shown.
Raw resource observations from partial runs remain available in JSON. Wall time
includes shadow verification in A and may include warm caches; do not use noisy
or invalid timing to declare a superior arm. This protocol does not rank kernel
latencies, particularly not latencies of incorrect candidates.

## Scope and limitations

This is real adaptive model interaction within a bounded schedule/recipe space,
not arbitrary CUDA source editing and not merely replay of a fixed candidate pool.
The readable bug names and recipe semantics supply clues to every arm. Removing
the rewrite is an obvious universal safe fallback, so B and C can repair equally
quickly. A's seeded incorrect acceptance follows from the gate design and is not
by itself evidence of inferior reasoning. One repeat per cell supports descriptive
closed-loop feasibility, not significance claims or demonstrated C-over-B benefit.
N=127 single-CTA T4 measurements do not establish large-workload speedups. Volta's
real-number equivalence is supplemented by GPU numeric testing; neither is a
claim of unrestricted IEEE equivalence or general correctness beyond the contract.
