# Validation status

This page distinguishes completed GPU evidence from checks of the current
standalone source repository. The [paper](docs/final_report.pdf) reports the
experiments; [README.md](README.md) gives commands for a new checkout.

## Completed GPU studies

| Study | Hardware | Completed evidence |
|---|---|---|
| Fixed candidate pool | T4 | 378 policy records across add/mul and A/B/C |
| Initial adaptive and seeded repair pilots | T4 | 7 adaptive sessions; separate 12-session repair matrix |
| Local repair with random controls | T4 | 36 sessions, 180 candidates |
| Diagnostic × loop comparison | T4 | 48 sessions; 128-node preflight |
| Six-structure debugging | T4 | 72 scheduled sessions: 71 valid and one retained model-service rejection |
| Optional executable-witness planner | T4 | 48-node preflight and 27 valid sessions |
| Optional executable-witness replication | L4 | 48-node preflight and 27 valid sessions |
| Shared automatic-filter ablation | T4 | 63-node preflight and 27 valid sessions after uniform audit correction |

T4 and L4 results are analyzed separately. A100 allocation was attempted, but
no A100 study completed. Device support in the source is not evidence of an
executed experiment.

## Latest automatic-filter ablation

The actual T4 preflight passed **861 project tests and 14 parser tests** before
model sessions started. Those counts describe that frozen GPU environment,
not an expected count for every later Python/dependency configuration.
The 63-node preflight produced 58 races and five equivalent endpoints; all
nodes passed numerical checks. The three tasks have 1/2/2 correct endpoints
and shortest repair distances of 3/2/2 edits.

| Condition | Valid sessions | Verified repairs | Full evaluations, including seeds |
|---|---:|---:|---:|
| `B_plan` | 9 | 6 | 35 |
| `C_text` | 9 | 9 | 30 |
| `C_filter` | 9 | 5 | 36 |

The primary comparison is `C_filter` versus `C_text`: six additional full
evaluations and four fewer repairs in nine matched pairs. Offline filtering
checks found no correct-endpoint exclusions or lost bounded repair paths;
this did not translate into lower online search cost.

The original transcript auditor counted an optional `structuredContent:null`
field as an extra payload. A uniform post hoc analysis-only correction ignored
that absent value while retaining strict comparisons for non-null/text results.
All 139 recorded MCP results matched their durable ledgers. The original
reports, corrected audit, failed searches and raw model sessions were retained;
no replacement sessions were run.

## Checking a fresh checkout

On Linux or WSL2, the CPU path is `pip install -e '.[dev,report]'` followed by
`python -m pytest tests -m 'not gpu and not nvcc' -q` and the parser command in
the README. Install `mcp>=2.3` separately to include optional MCP server tests.
GPU/nvcc tests and missing optional dependencies may be skipped. These tests
validate code and protocols; they do not replace an actual GPU preflight.

A fresh isolated Windows 11/Python 3.12.7 environment successfully installed
`.[dev,report]`, the pinned compiler and MCP 2.3; `pip check` passed. Parser
tests passed 14/14. The complete CPU suite stopped with seven collection errors
because the pinned compiler imports POSIX `fcntl`; the compiler CLI was blocked
for the same reason. This confirms Linux/WSL2 as the supported development path,
not native Windows. The repository's Ubuntu CI runs the CPU suite and parser
tests; its result is separate from the historical GPU validation above.

## Evidence and history

The source repository includes the paper and the small
[`exec_development_gate.json`](exec_development_gate.json) receipt used by new
preflights. This receipt binds the completed 96-node development audit to five
source hashes. It is not the raw 63-node evidence for the final experiment.

Full raw archives, generated compiler artifacts and transcripts are retained
outside Git. Their original local roots are listed here for matching the
separate evidence bundles; these are not required directories in a fresh clone:

| Evidence | Original evidence-root name |
|---|---|
| Development mechanism gate | `results/analysis/executable_diagnostics_dev_20261207_final/` |
| Optional planner, T4 | `results/t4_exec_repair_20261207/` |
| Optional planner, L4 | `results/l4_exec_repair_20261207/` |
| Final preflight | `results/filter_preflight_t4_20261207/` |
| Final matrix and corrected audit | `results/filter_ablation_t4_20261207/` |

The final matrix's canonical analysis is
`posthoc_recheck/report/filter_report.json`, accompanied by
`download_verification.json`, `analysis_metrics/` and `analysis_cases/` in its
evidence root. Archived source bundles preserve the sources used in each run.

The pre-publication root documents are preserved byte-for-byte:

* [Experiment history](docs/experiment_history.md), SHA256
  `719fe5a23489a0cbff486b656666444dc52276b1bea2e547e73e7227caa753da`.
* [Validation history](docs/validation_history.md), SHA256
  `079652199677722ef8066375d576e3d58a8eddcb800d4295fc2a5b7475350f9d`.

Those historical files contain observations and paths from earlier workspace
layouts. Statements such as “L4 pending” refer to their date, not current status.
