# Local repair experiment, version 1

Freeze this protocol, effective source hashes, and the complete real-GPU preflight before any model session. Keep unsuccessful and interrupted attempts. Do not replace unfavorable model runs.

## Task and budget

Two kernels (FP32 add and multiply), N=127, one 128-thread CTA, vector width 1. The source-visible two-store template has cut and offset in {63,64,65}, and guard in {lt,le}; all 18 nodes are compiled and evaluated per kernel. No legacy rewrite or identity replacement is allowed. Each edit changes exactly one parameter, to any allowed value, from any previously evaluated parent. Duplicate nodes reuse results and consume only a tool call.

The prescribed seeds are case_1=(65,64,lt) and case_2=(65,64,le). Preflight must observe numerical pass and an actual Volta diagnosis for each seed, and establish reachable verified repairs within five evaluations. No outcome is labeled from parameter names or a synthetic oracle. Unknown, unsupported, timeout, and error are unresolved, not detected bugs.

Each session evaluates exactly five distinct candidates, including the seed, with at most 24 MCP calls and 900 seconds. Invalid arguments consume a tool call but no candidate evaluation; a failed launched evaluation remains charged. An interrupted or incomplete session is retained and reported, with no automatic retry. After the fifth candidate the agent selects the accepted candidate with the minimum observed median latency; exact ties select the earliest evaluated candidate. If none is accepted, finish(null) records that outcome.

## Arms and repetitions

A exposes numerical results and timing; real Volta runs privately as a shadow measurement. B adds only an acceptance gate. C adds the same gate plus the actual verifier verdict and diagnostics. All other instructions, available edits, and budgets match.

T4: two kernels × two seeds × A/B/C × three independent sessions = 36 sessions. Use configured Codex model gpt-6-luna, CLI 0.174.0. Rotate A/B/C order across successive workload/repeat/case blocks; save the complete expected matrix before execution. Repetition is a new CLI session, not a claim that model sampling seeds are controlled.

If A100 is allocated, repeat the same protocol once per kernel/seed/arm (12 sessions) with a separate full GPU preflight. Keep hardware results separate. A failed allocation or a fallback T4 is not an A100 experiment.

## Same-budget random baseline

The baseline is an offline replay of the frozen real-GPU preflight table, not additional GPU sessions. Start from the same seed. At every step uniformly sample one distinct unvisited node from the deduplicated frontier of all visited nodes, using the earliest visited adjacent node as its recorded parent. The trajectory ignores numeric and verifier outcomes. Stop at five evaluated nodes. Save every RNG seed and full trajectory for 1000 reproducible trials per kernel/seed; identify the first three for matched-size illustrations.

Evaluate each trajectory under R-A (numerical acceptance) and R-V (numerical pass plus actual Volta equivalence). R-V is the shared random-search control for B and C. Select the minimum preflight-measured median latency among admitted nodes, tie-breaking by visit order. Do not compare replay wall time or tokens with real agents.

## Measurements and preservation

Primary outcomes: verified-repair discovery by candidate budget (including seed), final selected correctness, and charged evaluations from the seed to the first verified repair. Report each seed separately as well as aggregates. Include incomplete outcomes, first-repair censoring, numerical/verifier failure counts, tokens reported by the CLI, and tool calls. Small timing differences are not large-workload speedups; observed source-local edits are not arbitrary CUDA synthesis.

Retain exact commands, stdout/stderr, full agent JSONL, every MCP call and response, candidate/selection ledgers, source/IR/CUDA/PTX, compiler manifests/cache artifacts, raw adapter and Volta streams, timings, hardware/software versions, the executed notebook, and SHA-256 manifests. Exclude authentication material. Analyze actual observations and report no C advantage unless supported by these runs.
