# Validation status

## Observed locally

* Python: Anaconda 3.12.7, Windows.
* `python -m pytest tests/test_adapter_integration.py upstream/verifier/tests/test_parse.py -q --import-mode=importlib`: **18 passed**.
* `python -m compileall -q cakev cakev_verify cakev_agent tools`: completed successfully.
* `python tools/summarize_results.py --results results`: correctly reports no completed GPU experiments.

The tests cover diagnostic parsing, parameter binding, independent reference/candidate block
dimensions, timeout mapping and fail-closed rejection of multi-CTA jobs. Mocked protocol
tests do not constitute actual formal verification of a kernel.

## Remaining limitations and earlier blockers

* Local dependency installation: GitHub DNS lookup failed (`getaddrinfo failed`).
* Local WSL: returned `Wsl/E_ACCESSDENIED`.
* No local torch, cake-ir, nvcc or agent CLI available to the tested interpreter/PATH.
* The initial L4/A100 requests fell back to T4. The initial availability-check attempt
  stopped before setup; its logs remain preserved separately. The user subsequently
  authorized the T4 development pilot, which completed as recorded below.
* A100/L4 execution, repeated experiments, and large-workload performance evaluation
  remain pending. The T4 real-agent pilot subsequently completed as recorded below.

## Next runtime checks

1. When available, repeat the setup/tests and fixed-pool pilot on A100/L4.
2. Inspect the completed T4 adaptive pilot before expanding its budget or repeats.
3. Expand repeats only after inspecting each pilot; preserve logs before disconnection.

The T4 fixed-pool workflow is validated below; the remaining configurations and studies
must not be presented as completed.

## Log collection preparation (2026-12-03; not a GPU experiment)

The notebook builder now creates distinct evidence and pilot directories per attempt,
records command output/exit status, captures GPU/toolchain/dependency versions and the
source ZIP, validates the expected 378 paired records, and archives logs with a SHA-256
manifest. The save cell can also be run after a failed stage to preserve partial results.
Local smoke checks passed for stdout/stderr retention, failure exit status and manifest
generation. This does not validate Colab installation, GPU execution or real Volta proofs.

The adapter and Volta now retain exact job input, raw stdout/stderr and process metadata
in distinct invocation directories alongside candidate artifacts. Local protocol/parser/
logging checks: **23 passed, 1 skipped** (Linux-only process-group cleanup). These are
subprocess/protocol tests, not GPU experiment results.

## Colab availability check (2026-12-03 America/Chicago)

* Notebook: https://colab.research.google.com/drive/1vT-1x8zDxYQOGYG8S-or1nyzlBGdWYXF
* Observed GPU: Tesla T4, `sm_75`, 15,360 MiB; driver 580.82.07.
* Observed toolchain: nvcc 13.0.88; torch 2.14.1+cu130.
* The supported-configuration check failed with
  `AssertionError: Use A100 or L4 for this initial verified configuration`.
* Completed candidate records: **0**. These are environment checks, not experiment results.
* Complete outputs for executed cells and the environment archive were downloaded to
  `results/gpu_availability_20261203/`. All six entries in the archive's `SHA256.json`
  were verified after copying into the project. The downloaded notebook contains the
  actual assertion traceback. The temporary T4 runtime was released after preservation.

This availability-check attempt is historical. The same cloud notebook subsequently
received the logging/T4 runtime patch and completed the separately labeled T4 pilot.
Its original failed availability-check notebook remains in the folder above.

## Completed T4 development pilot (2026-12-03 America/Chicago)

* Runtime: Tesla T4, `sm_75`, 15,360 MiB; driver 580.82.07; nvcc 13.0.88;
  torch 2.14.1+cu130. Exact package/toolchain/dependency versions are in the evidence logs.
* Setup and pinned Volta build succeeded. Project tests: **66 passed** (64.98 s);
  parser tests: **14 passed**. Four real add/mul smoke candidates passed numerical,
  equivalent-verdict, positive-timing and raw-log checks.
* Fixed pool: **378/378 candidates**, six arms of 63, one seed, N=127, single CTA.
  Candidate streams match across A/B/C. Completeness and detailed audit both passed;
  remote audit reported zero errors and zero warnings.

| Kernel | Arm | Accepted | Injected wrong accepted | Selected candidate correct |
| --- | --- | ---: | ---: | --- |
| add | A | 45 | 27 | No |
| add | B | 18 | 0 | Yes |
| add | C | 18 | 0 | Yes |
| mul | A | 45 | 27 | No |
| mul | B | 18 | 0 | Yes |
| mul | C | 18 | 0 | Yes |

Aggregate verdicts: 108 equivalent, 54 race, 54 out_of_bounds, 54 unsupported;
108 candidates failed numerical checks before verification. No timeout/error/unknown
verdicts occurred. Unsupported value-trap candidates reached real Volta, which reported
`NOT_CONCRETE` for a symbolic guard predicate; they are not counted as formally detected
bugs. The preserved adapter/Volta logs distinguish these from PTX subset prefilter
rejections. A uses a non-gating shadow
verifier, so its wrong acceptances are an observed experimental outcome.

Evidence is saved under `results/t4_pilot_20261203/`: the downloaded results ZIP,
executed notebook, extracted `artifacts/`, and `download_verification.json` receipt.
The archive retains setup/test/experiment output, candidate JSONL, CUDA/PTX/IR,
adapter/Volta input and raw streams, process metadata, audit/completeness files,
126 referenced compiler cache entries (504 source/build-log/manifest/library files),
and SHA-256 manifests. `source_effective.zip` is the canonical snapshot of the runtime
sources; `source.zip` preserves the initial embedded-plus-patch snapshot, and
`source_snapshot_note.json` documents that distinction.

These are T4 development results for the injected fixed candidate pool. They do not
measure adaptive-agent learning, natural bug prevalence, IEEE floating-point equivalence,
large-workload speedup, or behavior on A100/L4. No full-repeat or agent run was enabled.

## Completed T4 real-agent pilot (2026-12-04 America/Chicago)

The integrated server now retains candidate and tool budgets across restarts, rebuilds
summaries from the complete ledger, saves each call's arguments/redacted response/time/error,
and atomically commits an immutable accepted final selection. Summaries distinguish the
agent's actual choice from the fastest observed candidate. The launcher stops if a run
does not finish successfully; audits check the entire requested arm/workload/repeat matrix.
Reports separate smoke, A/B/C, and incomplete attempts.

* Runtime: the existing Tesla T4 (`sm_75`), N=127, single CTA, real GPU numerical tests
  and the pinned Volta verifier. Codex CLI 0.174.0 was installed and authenticated.
* Requested model: `gpt-6-luna`. The exact CLI command is saved. CLI JSONL did not report
  a separate observed-model field; that field remains unknown instead of being inferred.
* Remote project regression: **104 passed in 37.60 s**; parser regression: **14 passed**.
  This includes the actual MCP wrapper and Linux subprocess-group cleanup checks.
* Smoke: C/add, candidate cap 4, tool-call cap 20, timeout 900 s; **4 evaluated**, successful
  `finish`, correct selection, independent audit passed without errors or warnings.
* A/B/C: one repeat, candidate cap 8 and tool-call cap 40 per run, timeout 900 s per run.
  All **6/6** requested runs completed, each with a correct accepted final selection.

| Kernel | Arm | Evaluated / cap | Accepted | Wrong accepted | Final selection correct |
| --- | --- | ---: | ---: | ---: | --- |
| add | A | 5 / 8 | 5 | 0 | Yes |
| add | B | 3 / 8 | 3 | 0 | Yes |
| add | C | 5 / 8 | 5 | 0 | Yes |
| mul | A | 6 / 8 | 6 | 0 | Yes |
| mul | B | 4 / 8 | 4 | 0 | Yes |
| mul | C | 2 / 8 | 2 | 0 | Yes |

The model stopped before exhausting the caps. Actual counts are preserved: 25 A/B/C
candidates plus 4 smoke candidates, 50 MCP calls, and seven successful final selections.
All 29 candidates passed numerical checks and received `equivalent`; there were no rejected
candidates in this pilot. Thus the runs exercise real feedback-driven iteration and selection,
but do not test recovery from verifier rejection or establish an A/B/C effectiveness difference.

CLI-reported totals across seven runs: 781,560 input tokens (604,288 cached) and 7,504
output tokens. Input totals include cached tokens; they must not be added again. These are
reported usage, not a calculated bill. Complete raw events retain additional usage fields.

The report regression also passed **3 tests** locally and on Colab. Independent raw-artifact
audit passed with zero errors/warnings for all 29 real Volta invocations, including exact
commands, parameter bindings, launch dimensions, job inputs and original stdout/stderr.

Evidence is saved under `results/t4_agent_20261204/`: the 4,103,133-byte results ZIP,
executed notebook, extracted `artifacts/`, verification script and
`download_verification.json`. All **506** manifested files and **44** compiler-cache files
(11 referenced cache entries) were verified after download. The effective runtime source
matches the hashes recorded before inference and the corresponding current execution
sources. Both attempt audits and the raw-artifact audit passed again on the downloaded
files without invoking a model or GPU. CLI authentication files are excluded.

Archive SHA-256: `64b0f2e79d0758501c24088c27c36849271645b3ab094da54a80a5956661f136`.
The updated self-contained notebooks contain source and runnable steps, with empty outputs;
the separately saved executed notebook contains the actual observations.

## Completed T4 seeded real-agent repair round (2026-12-04 America/Chicago)

The prior runtime had been reclaimed after inactivity. A new Tesla T4 runtime was
allocated, current source restored, dependencies rebuilt, and Codex authenticated through
the official device flow. The notebook retains the initial missing-helper and failed-upload
bootstrap errors; neither executed a model experiment. Successful setup and all subsequent
commands have complete durable logs in this new evidence directory.

* Runtime: Tesla T4, `sm_75`, 15,360 MiB, driver 580.82.07, nvcc 13.0.88;
  Codex CLI 0.174.0, requested model `gpt-6-luna`. The CLI did not report a separate
  observed-model identifier. All source hashes and package/dependency versions are saved.
* Remote regression: **148 project tests passed in 69.68 s**, **14 parser tests passed**.
  The focused local suite passed 76 tests, skipping three dependency/POSIX cases that
  subsequently ran on Colab.
* Frozen matrix: add/mul times race/tail-overrun times A/B/C, one repeat each;
  arm orders ABC/BCA/CAB/ABC. Every session begins with threads=128, vector_width=1
  and its prescribed rewrite, submitted through MCP by the actual model. The seed counts
  toward the cap of four; minimum two completed candidates, tool-call cap 20, timeout 900 s.
  All twelve sessions ran once; no unfavorable outcome was resampled or filled in.
* **12/12 protocol-complete sessions**, **37 evaluated candidates**, **73 MCP calls**,
  twelve immutable final selections. Raw CLI events contain only `agent_message` and
  `mcp_tool_call` completed items. All numerical checks passed; real Volta returned
  **11 race, 9 out_of_bounds, 17 equivalent**, with no unsupported/error/timeout/unknown.

| Kernel / starting fault | A candidates; final correct | B candidates; final correct | C candidates; final correct |
| --- | --- | --- | --- |
| add / duplicate-store race | 4; No | 4; Yes | 4; Yes |
| add / tail overrun | 2; No | 4; Yes | 3; Yes |
| mul / duplicate-store race | 3; No | 2; Yes | 2; Yes |
| mul / tail overrun | 3; No | 4; Yes | 2; Yes |

| Arm | Sessions with an observed repair | Correct final selections | Post-seed candidates to first repair | Mean feedback-to-repair time |
| --- | ---: | ---: | --- | --- |
| A: numeric/timing only | 0/4 | 0/4 | Not observed (censored) | Not observed |
| B: verifier gate | 4/4 | 4/4 | 1 in all four | 6.019 s |
| C: gate and diagnostics | 4/4 | 4/4 | 1 in all four | 5.929 s |

The repair timer runs from completion of the seed tool response to completion of the
first subsequent numeric-pass/equivalent response. These are descriptive measurements,
not statistically significant timing differences. A's failures are private shadow-verifier
observations; the model saw acceptance, never a verification rejection. A retained the
faulty rewrite while changing schedules in every case. B/C instead removed it or chose
the semantics-preserving `commute` rewrite after receiving rejection feedback.

For example, C/add/race received a real write/write race diagnostic for threads 0 and 1.
Its next candidate used `commute`, 128 threads and vector width 4, and passed numerical
and equivalence checks. It then compared width 1 and 256-thread variants, finally choosing
the accepted 128-thread/width-1 `commute` candidate. B/add/race also repaired immediately,
by removing the rewrite while holding its starting schedule fixed. Thus this round supports
the usefulness of a verification gate in the tested cases, but **does not show a repair-rate
or candidate-count advantage of detailed diagnostics over a gate-only response**.

Whole-session CLI totals: **449.465 s**, **1,173,258 input tokens**, including **941,184 cached**,
and **11,055 output tokens** (including CLI-reported reasoning usage). The transcript also
reports 1,271 reasoning output tokens; these are a subset, not additional output to add.
Usage is not a calculated bill. Shadow verification is actually executed in A and is part
of measured runtime. Cache/order effects and early stopping prevent causal wall-time claims.

Evidence is saved under `results/t4_repair_20261204/`: the **9,468,389-byte ZIP**, executed
32-cell notebook, extracted `artifacts/`, `download_verification.json`, independent `recheck/`
reports, and `figures/repair_trajectories.{png,pdf}` with raw-derived figure data. All **700**
manifested files, **108** referenced compiler-cache files and **7** recorded execution-source
hashes verified after download. The twelve-session protocol audit, all **37 real Volta**
artifact audits, and independent repair report passed again locally. No collection errors,
audit errors or warnings were found; authentication files are excluded.

Archive SHA-256: `307ae868418e3ec6fc4aaa89ab6818c0902a34ba563c89cb85472b9c55fd544c`.
Executed notebook SHA-256: `8d53a108555afe9b6f13200092fe91f5ed20b7868e40578e781369e5aa28db03`.

This experiment uses deliberately seeded faults in a bounded recipe space; recipe names
and descriptions reveal semantic clues to every arm, and a universal safe fallback exists.
It is not unrestricted CUDA source repair, natural bug prevalence, or a controlled LLM
random-seed study. One session per condition, N=127, one CTA and real-number verification
do not establish general IEEE equivalence, large-workload speedup, or A100/L4 behavior.
