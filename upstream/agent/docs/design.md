# CAKE-V agent scaffold design

Scope: the "LLM agent scaffold, optimization loop, and feedback interface" from the proposal.

## 1. Goals and constraints

- The agent changes only schedule parameters; the scaffold builds the IR with the `cake-ir` builder. The agent writes neither CUDA nor IR source.
- Two agents are supported, Claude Code (`claude -p`) and Codex (`codex exec`). Both use the same MCP server and see the same tools.
- Three setups run under the same budget:
  - A: compiler checks plus numeric tests;
  - B: A plus a VOLTA acceptance gate;
  - C: B plus VOLTA diagnostics fed back to the agent.
- Metrics: verified fraction, incorrect acceptances, iterations to the first verified candidate, verification overhead, best valid GPU latency, repair rate (the fraction of equivalence failures followed by a verified candidate within 3 candidates), and a separate count of candidates with no verdict (`unproved` or `error`).
- PTX export and GPU execution from the compiler module, and the VOLTA adapter from the verifier module, plug in through the interfaces in Section 4. Until then, stubs take their place and always return `not_run`.

Prior work used:

| Source | What we borrow |
|---|---|
| CAKE §3–4 | Four-stage loop (generate → pre-compile filtering → execution check → evidence routing); diagnostics split into gate, report and hint; a workload contract that fixes shape, oracle and budget |
| AutoMegaKernel `amk_mcp.py` | One MCP server shared by Claude Code and Codex; a uniform verdict format |
| K-Search | Separate records of each candidate's intent, parameters and execution evidence |
| EAT | The agent can access only a restricted working directory |

## 2. Architecture

```mermaid
flowchart LR
    subgraph Agent["agent process (claude -p or codex exec)"]
        LLM[LLM]
    end
    subgraph Server["cakev MCP server (stdio subprocess)"]
        T[tools]
        P[pipeline]
        G[gate]
        F[feedback filter]
        L[ledger]
    end
    LLM <-- MCP --> T
    T --> P
    P --> G
    P --> F
    G --> L
    F --> L
    P -.interface.-> K1[PTX exporter]
    P -.interface.-> K2[GPU evaluator]
    P -.interface.-> V[equivalence checker]
    L --> R[metrics]
```

Flow of one run:

1. `cakev.launch` creates the run directory from the workload, arm, budget and agent type, writes `run.json` and the task description, then starts the agent.
2. The agent's built-in shell, file editing and network tools are all disabled; it can call only the cakev MCP tools.
3. Every `submit_candidate` goes through the full pipeline. The result is written to the ledger, filtered by arm, and returned to the agent.
4. Once the candidate budget is used up, `submit_candidate` returns `budget_exhausted`; once the total tool-call limit is reached, every tool returns `budget_exhausted`. The agent then finishes.
5. `cakev.metrics` reads the ledger and computes the metrics.

### 2.1 Candidate pipeline

| Stage | Implementation | On a CPU node |
|---|---|---|
| `verify` | Parameters → `ScheduleBuilder` → `Kernel`, then `cake_ir.verify()`, returning every `Diagnostic` | Runs |
| `lower` | `CudaCodegen.lower()`, producing `.cu` | Runs |
| `compile` | `Compiler.compile()`, calling nvcc to build a shared library | Runs (needs `module load cuda`) |
| `ptx` | **PTX exporter interface** (compiler module) | Stub |
| `numeric` | **GPU evaluator interface** (compiler module): numeric test and timing | Stub, or the temporary `torch` implementation (needs a GPU) |
| `equivalence` | **Equivalence checker interface** (verifier module): PTX equivalence of the reference kernel and the candidate | Stub |

When a stage does not pass, the stages that depend on it are recorded as `not_run`. `equivalence` depends only on `ptx`, not on `numeric`, so arm A also records an equivalence result for every candidate.

### 2.2 Where the arm takes effect

The arm affects only two things: whether the gate requires equivalence to pass, and how much equivalence information the feedback contains. The pipeline itself is identical in all three arms.

| | A | B | C |
|---|---|---|---|
| Runs the `equivalence` stage | Yes (only to count incorrect acceptances afterward) | Yes | Yes |
| Gate requires `equivalence == passed` | No | Yes | Yes |
| `equivalence` in feedback | Absent | Only `accepted=false` with reason `verification_gate` | Full status and diagnostics |

Arm A also runs VOLTA because "incorrect acceptances" needs to know whether an accepted candidate is actually correct. Arm A's agent never sees this result; it goes only to the private ledger.

## 3. Abstraction rules

1. **One way to act.** The agent acts only through MCP tools. Both agents' built-in tools are disabled (Claude Code: `--tools ""`; Codex: `--disable shell_tool --disable unified_exec` with a read-only sandbox).
2. **One readable directory.** The agent reads only `public/`, through `list_artifacts` and `read_artifact`. The ledger and hidden verification results live in `private/`, which no tool returns.
3. **The arm is read only in `policy.py`.** `accept()` decides acceptance, `visible_stages()` decides which stage results and files the agent sees, `render_feedback()` builds the feedback, and `verification_rules()` adds the per-arm prompt rules. New features must not branch on the arm anywhere else.
4. **Unproved is not passed.** `unproved` (inconclusive, timeout, unsupported), `error` and `not_run` never pass the gate.
5. **One stage result format.** Every stage returns `StageResult(stage, status, diagnostics, artifacts, metrics, seconds)`, with `status` one of `passed`, `failed`, `unproved`, `error`, `not_run`. External modules return results in this format.
6. **A candidate's identity is its IR digest.** Resubmitting the same digest returns the stored result. It uses no candidate budget but counts toward the tool-call limit.
7. **The server enforces budgets.** The candidate budget counts distinct `submit_candidate` calls; a separate total tool-call limit stops the agent from looping on repeated actions.
8. **Runs are independent.** Runs share no memory or experience; the agent sees only the current run's `public/` directory.
9. **Everything is recorded.** Every tool call (arguments, return value, duration) and every candidate's full stage results go to the ledger; the agent's full transcript is saved in `transcript/`.

## 4. Interfaces

### 4.1 Data types (`cakev/types.py`)

```python
class Status(str, Enum):
    PASSED = "passed"; FAILED = "failed"; UNPROVED = "unproved"
    ERROR = "error"; NOT_RUN = "not_run"

@dataclass
class StageResult:
    stage: str
    status: Status
    diagnostics: list[dict]          # each has at least code and message; optional path, severity, notes
    artifacts: dict[str, str]        # name -> path relative to the run directory
    metrics: dict[str, float]        # for example max_abs_error, latency_us
    seconds: float
```

### 4.2 External module interfaces (`cakev/backends.py`)

```python
class PtxExporter(Protocol):          # compiler module
    def export(self, kernel: Kernel, cuda_source: Path, out_dir: Path) -> StageResult: ...
    # on passed, artifacts["ptx"] points to the .ptx file

class GpuEvaluator(Protocol):         # compiler module
    def check(self, kernel: Kernel, artifact: CompiledArtifact,
              workload: Workload, out_dir: Path) -> StageResult: ...
    # numeric correctness; artifact is the cake-ir CompiledArtifact from the compile stage
    def time(self, programs: dict[str, tuple[Kernel, CompiledArtifact]],
             workload: Workload, rounds: int) -> dict: ...
    # interleaved timing of several programs; per program: median/p10/p90/std/sample count/
    # per-round medians/round-to-round spread/raw samples

class EquivalenceChecker(Protocol):   # verifier module
    def check(self, reference_ptx: Path, candidate_ptx: Path,
              workload: Workload, out_dir: Path) -> StageResult: ...
```

Status mapping for `EquivalenceChecker`:

| VOLTA result | `status` | `diagnostics[].code` |
|---|---|---|
| equivalent | `passed` | |
| inequivalent | `failed` | `VOLTA_INEQUIVALENT` |
| race or deadlock | `failed` | `VOLTA_RACE` / `VOLTA_DEADLOCK` |
| inconclusive, timeout, unsupported | `unproved` | `VOLTA_INCONCLUSIVE` / `VOLTA_TIMEOUT` / `VOLTA_UNSUPPORTED` |
| tool error | `error` | `VOLTA_ERROR` |

When VOLTA can provide one, a `failed` diagnostic carries an optional `counterexample` field, which arm C's agent sees:
- inequivalent: `{"output", "index", "expected", "actual"}`, the wrong output element and the symbolic expressions on both sides;
- race: `{"address", "threads"}`, the conflicting address and threads;
- deadlock: `{"barrier", "threads"}`, the barrier and the threads stuck at it.

The `backends` field in `run.json` selects implementations by name, for example `{"ptx": "stub", "gpu": "stub", "equivalence": "stub"}`. A new implementation needs one entry in the registry in `backends.py`.

`gpu: "torch"` (`cakev/gpu.py`) is a temporary implementation for verifying arm A end to end before the compiler module's GPU execution is integrated:
- **Correctness:** inputs come from a fixed seed and the output is pre-filled with NaN. Elementwise outputs must match PyTorch bit for bit, and GEMM outputs must be within the tolerance of a float64 reference; otherwise the stage returns `NUMERIC_MISMATCH`.
- **Timing:** a single launch (about 12–16 µs) is close to the CUDA event resolution (about 1 µs), so each sample runs enough consecutive launches to last at least 1 ms and averages them. These launches rotate over several input buffer sets whose total size exceeds twice the L2 size, so data comes from DRAM.
- **Reference:** every measurement places the reference schedule in the same interleaved rounds (with the order rotated each round) and reports the paired speedup, per-round speedups and round-to-round spread.

The numeric stage's metrics include `latency_us`, `p10_us`, `p90_us`, `reference_latency_us`, `speedup_vs_reference` and `round_noise_pct`; raw samples and the timing method go to `timing.json`, which the agent can read.

Compilation always adds the nvcc options `-cudart=shared` and `-Xptxas=-v` (`pipeline.CUDA_FLAGS`):
- `-cudart=shared`: by default nvcc links cudart statically and does not export its symbols. `cake-ir` checks the GPU architecture by looking up `cudaGetDevice` through ctypes when it loads the `.so`, which fails with static linking.
- `-Xptxas=-v`: writes register, shared memory and spill usage to `build.log`, so the agent can analyze causes.

### 4.3 MCP tools (`cakev/server.py`)

| Tool | Input | Returns | Uses candidate budget |
|---|---|---|---|
| `describe_task` | None | Workload, parameter meanings, remaining budget | No |
| `verify_schedule` | Parameters | Result of the `verify` stage | No |
| `submit_candidate` | Parameters, `rationale` (hypothesis and predicted effect) | Full feedback filtered by arm, and `accepted`; a resubmission returns the stored result | Yes (except a repeated digest) |
| `compare_candidates` | 1–4 keys of candidates that passed the numeric test, 1–5 rounds | Timing of these candidates and the reference schedule in fresh interleaved rounds (without raw samples); the full result goes to `comparisons/<n>.json` | No |
| `list_candidates` | None | Parameters, rationale, result and timing of submitted candidates | No |
| `list_artifacts` | Subdirectory | Files under `public/` | No |
| `read_artifact` | Relative path, optional line range | File contents; rejects paths outside `public/` | No |

Every tool counts toward the total call limit.

### 4.4 Parameter space (`cakev/workloads.py`)

Parameters are a `dict[str, int]` whose keys the workload defines. `describe_task` lists each parameter's meaning and reference value.

| Workload | Parameters | Reference values | Numeric comparison |
|---|---|---|---|
| `f32_add`, `f32_relu` (`N = 2^20`) | `block_threads`, `num_warps`, `vector_width`, `alignment` | 256, 8, 4, 16 | Bitwise equal to PyTorch |
| `f32_gemm` (`M = N = K = 1024`, `cake-ir` SIMT GEMM) | `tile_m`, `tile_n`, `tile_k`; the block has `tile_n × tile_m` threads, and the warp count follows from that | 16, 16, 16 | Maximum absolute error against a float64 reference at most `1e-2` |

Elementwise kernels are limited by memory bandwidth, and their schedules differ in latency by less than 2%. GEMM tile shapes clearly affect memory coalescing, occupancy and shared memory reuse, so GEMM tests the agent's search ability.

The scaffold deliberately does not validate parameters in advance. `cake-ir` reports illegal values, and that is exactly arm A's compiler feedback:
- **Verifier:** for example `vector_width=8` gives `ELEM006`, `alignment` below `vector_width * 4` gives `ELEM007`, and a GEMM tile with more than 1024 threads gives `SCHED001`/`SCHED003`.
- **nvcc:** the verifier does not check the static shared memory limit. A GEMM tile of `32 × 32 × 256` needs 64 KB; it passes verify but fails in nvcc, with the reason in `build.log`.
- **IR construction:** when the keys are wrong, or `cake-ir` cannot build the IR (for example a tile of 0), the tool returns `invalid_params` and uses no candidate budget.

### 4.5 Agent launch options

| Agent | Key options |
|---|---|
| Codex | `codex exec --json --ignore-user-config -s read-only --disable shell_tool --disable unified_exec ...`; `-c mcp_servers.cakev.default_tools_approval_mode="approve"` (otherwise exec mode rejects MCP calls) |
| Claude Code | `claude -p --tools "" --strict-mcp-config --mcp-config <file> --allowedTools mcp__cakev --permission-mode dontAsk --setting-sources "" --output-format stream-json` |

The full command is written to each run's `transcript/command.json`.

### 4.6 Agent prompt and experiment rules (`launch.AGENT_PROMPT`)

In the first GPU run, the agent treated a difference of one timer tick (about 1 µs) as an improvement. The prompt now includes these rules, identical in all three arms:

| Rule | Source |
|---|---|
| Each candidate states a hypothesis and predicted effect in `rationale`, changing one idea at a time | AutoMegaKernel "One focused change per experiment"; K-Search's predictions and PERF_GAP reflection |
| When a result differs from the prediction, read `build.log`, `timing.json` and `kernel.cu` before explaining the cause | KernelOPT summarizer's causal attribution requirement |
| A difference counts as an improvement only if it is at least 2% and larger than the round-to-round spread; otherwise it is a tie and the simpler schedule wins | AutoMegaKernel's 1–2% keep threshold; KernelOPT `performance_verdict` requires gains above `noise_pct` |
| Before naming the best candidate, re-measure it against the runner-up with `compare_candidates` and require it to be faster in every round | KernelOPT finalize's interleaved rounds and "wins every round"; AKO4ALL's final re-measurement; EAT's three independent evaluations |
| The final reply gives latency, speedup, the measured spread and the confirming comparison, and says plainly when differences are within noise | AKO4ALL reports median, standard deviation and minimum when choosing the final result |

Only the verification rules differ by arm. `policy.verification_rules(arm)` appends them to the end of the prompt:
- A: nothing is appended, and the agent does not know an equivalence check exists;
- B: states that a gate exists and that `rejected_at: verification_gate` means the candidate was not proven correct, with no further detail;
- C: explains the meaning of the `equivalence` stage's statuses. On `failed`, the agent reads the diagnostic, the `counterexample` and the log, states the cause in the next rationale and changes the parameter responsible. `unproved` and `error` are not bugs and need no fix, but the candidate is not accepted.

## 5. Run directory

```
runs/<run_id>/
  run.json                 workload, arm, agent, model, budget, backends
  public/                  readable by the agent
    TASK.md
    candidates/<digest12>/params.json, kernel.json, kernel.cu, build.log, feedback.json
                           and other files produced by visible stages
  private/                 not readable by the agent
    ledger.jsonl           one line per tool call
    candidates.jsonl       full stage results of each candidate (including hidden equivalence results)
    candidates/<digest12>/ every file the pipeline writes
    reference/             reference kernel outputs (including the reference PTX)
    nvcc-cache/            cake-ir's compile cache
  transcript/              agent stdout/stderr (Codex --json, Claude stream-json)
```

## 6. Test plan (CPU node)

| Test | Problem it prevents |
|---|---|
| Reference parameters build, pass verify and generate CUDA | Workload definitions out of sync with `cake-ir` |
| Illegal parameters return diagnostics with codes (for example `ELEM006`, `SCHED`) | Lost compiler feedback |
| With nvcc, the `compile` stage builds a shared library | Misconfigured compile stage |
| Gate: A accepts a candidate that failed equivalence, B/C reject it; B/C reject `unproved` | The gate accepting unproven candidates |
| Feedback and prompt: A has no equivalence fields or rules, B has only the gate reason, C has full diagnostics | Arms A/B leaking VOLTA information |
| Scripted tool-call sequence (replay test): a repeated digest uses no budget, submissions are rejected after the budget runs out, `read_artifact` refuses `private/` and paths outside the run, a repair is counted after an equivalence failure | Counting errors and information leaks |
| One end-to-end Codex (`gpt-6-luna`) run on a CPU node with only MCP tools enabled | CLI option and MCP connection errors; the agent bypassing restrictions |

Tests use test doubles only for external modules (PTX, GPU, VOLTA); the `cake-ir` parts all use the real implementation.

## 7. Open questions for teammates

1. **The search space must contain incorrect candidates.** For every legal parameter, the current `cake-ir` lowering generates correct code (it always adds bounds checks), so VOLTA will not reject any candidate that compiles, and arms A, B and C will give the same results. The compiler module needs lowering parameters that can produce wrong code, for example:
   - `tail_guard: bool`: when off, removes the `index < numel` check;
   - `grid_stride: bool` with `blocks`: a fixed grid may not cover every element.

   In addition, the numeric test covers only a fixed shape. For VOLTA to matter, errors should appear only where the numeric test does not look. The verifier module needs to confirm whether VOLTA checks a wider range of shapes than the numeric test. New lowering parameters plug in as new workload parameters.
2. **VOLTA's scope for tile changes.** VOLTA compares one CTA of each kernel, and changing tile sizes changes the number of CTAs. The verifier module needs to confirm whether VOLTA can check two SIMT GEMM tile configurations, or whether every such candidate will be `unproved`.
3. **VOLTA's inputs.** The interface assumes VOLTA takes two PTX files and a workload description. The verifier module needs to confirm what other launch information it requires.
