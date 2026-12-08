# CAKE-V

[![CPU checks](https://github.com/fkd21/cakev-integrated/actions/workflows/cpu.yml/badge.svg)](https://github.com/fkd21/cakev-integrated/actions/workflows/cpu.yml)

CAKE-V is a CS 521 course project on verification-guided repair of GPU kernels.
It connects the `cake-ir` compiler, numerical checks, the Volta verifier, and an
agent through auditable MCP tools. The experiments distinguish verification as
a correctness gate from diagnostic feedback as search guidance.

[Final report (PDF)](docs/final_report.pdf) · [LaTeX source](final_report/) ·
[Validation](VALIDATION.md) · [Experiment history](docs/experiment_history.md)

This repository is the standalone `integrated` project. All commands below run
from its root; no parent checkout is required. Raw experiment archives, compiler
caches and model transcripts are retained separately from this source repository.

## Install and run CPU tests

Use Linux (or WSL2), Python 3.11 or newer, and Git. The pinned compiler depends
on POSIX `fcntl`, so the complete CPU workflow does not run on native Windows.

```bash
git clone https://github.com/fkd21/cakev-integrated.git
cd cakev-integrated
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,report]'
python -m pytest tests -m 'not gpu and not nvcc' -q
python -m pytest upstream/verifier/tests/test_parse.py -q
```

The editable install fetches the pinned `cake-ir` commit. Optional dependency
tests skip when their dependency is absent. To include MCP server tests without
installing PyTorch, install `python -m pip install 'mcp>=2.3'` and rerun the CPU
test command. CPU checks do not compile or execute CUDA kernels.

## Set up a GPU runtime

On Linux or a Colab GPU runtime, start with an NVIDIA GPU, a compatible driver/CUDA toolkit with `nvcc`,
CUDA-enabled PyTorch in the active Python environment, Rust/Cargo, Git and Linux
build dependencies (`build-essential`, `m4`, `libz3-dev`). The setup script uses
the existing PyTorch installation and builds the pinned Volta source.

```bash
bash tools/setup_linux.sh
source env.sh
python -m cakev --target sm_75 doctor
```

Use the actual device target: T4 `sm_75`, A100 `sm_80`, or L4 `sm_89`.
The experiment runners check the device name and compute capability. T4 and L4
have completed studies; A100 support has not been exercised in a completed study.
For a small T4 numerical/Volta/timing smoke test, with no model calls:

```bash
python tools/smoke_t4.py --out results/t4-smoke-001
```

Each smoke/experiment output directory must be new. Run `source env.sh` again
when starting a new shell.

## Run the latest 27-session ablation

The [frozen protocol](tools/filter_protocol.md) compares `B_plan` (gate feedback),
`C_text` (diagnostic text), and `C_filter` (the same text plus executable witness
filtering). All conditions share automatic bounds checks, retained parents and
one/two-edit plans. The matrix has three tasks and three repeats per condition.

The GPU preflight requires the included
[`exec_development_gate.json`](exec_development_gate.json), which binds the
completed development audit to five source files. It then evaluates all 63 new
task nodes on the current GPU. This stage makes no model requests.

```bash
source env.sh
python tools/run_filter_round.py --stage preflight --target sm_75 \
  --offline-gate exec_development_gate.json --out results/filter-001
```

For model sessions, install Node.js/npm and the frozen Codex CLI version, then
authenticate in the same runtime. Access to the requested `gpt-6-luna` model is
required. The launcher uses Codex App Server and records native tool and token
events.

Use a fresh experiment runtime without inherited Codex `config.toml`, `AGENTS.md`
or agent-instruction files. The launcher checks for these before starting, so
each condition receives the recorded experiment instructions. Authenticate in
that runtime using the normal CLI login flow.

```bash
npm install -g @openai/codex@0.174.0
codex login --device-auth
codex login status
python tools/run_filter_round.py --stage agents --out results/filter-001
python tools/run_filter_round.py --stage collect --out results/filter-001 \
  --archive results/filter-001.zip
```

Per session, the limits are five full evaluations including the seed, 24 charged
tool calls, 256 source inspections, 512 witness replays, 900 seconds, and a
300,000 input-plus-output token threshold. Token enforcement occurs at native
usage updates; any overshoot is recorded. The first verified repair stops the
session. Failed or interrupted sessions are preserved without replacement.
Source files must remain unchanged between preflight and the agent stage.

The round contains `preflight/`, `agents/`, frozen source/protocol records, and
`report/filter_report.json`. To independently re-audit saved run data:

```bash
python tools/filter_evidence.py --results results/filter-001/agents \
  --preflight results/filter-001/preflight/preflight.json \
  --out results/filter-001-independent-report
```

The round drivers require this source checkout, including `tests/`, `tools/`
and `upstream/`; installing a wheel alone does not provide the experiment tree.

## Latest result

The completed T4 ablation has 27 valid sessions after a uniform transcript-audit
correction. All 63 preflight programs passed numerical tests; Volta found 58
races and five equivalent programs.

| Condition | Repaired sessions | Total full evaluations |
|---|---:|---:|
| `B_plan` | 6/9 | 35 |
| `C_text` | 9/9 | 30 |
| `C_filter` | 5/9 | 36 |

Full evaluations include seeds and failed searches. Executable filtering did
not reduce expensive search in this experiment: it used six more evaluations
than diagnostic text alone and repaired four fewer sessions. The report gives
the paired trajectories, internal analysis costs and earlier T4/L4 studies.
The audit correction treated optional `structuredContent:null` as absent;
all recorded tool results were checked against the original durable ledgers.
No model session was rerun for that correction.

## Project layout and paper

| Path | Purpose |
|---|---|
| `cakev/` | Compiler integration, candidate domains, controllers and experiment launchers |
| `cakev_verify/` | Volta adapter and diagnostic parsing |
| `cakev_agent/` | Agent launch and MCP integration |
| `tools/` | Setup, preflight, collection and independent audits |
| `tests/`, `upstream/` | Integrated tests and retained team reference material |
| `final_report/` | Paper source, bibliography and figures |
| `docs/` | Published PDF and preserved development history |

The paper builds without Python, CUDA or model access. With a TeX distribution
containing `acmart` and BibTeX:

```bash
cd final_report
pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
bibtex final_report
pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
```

[SOURCES.json](SOURCES.json) records the original team integration commits;
its checkout names are historical provenance, not runtime dependencies.
[THIRD_PARTY.md](THIRD_PARTY.md) identifies upstream projects and their licenses.
The material in `upstream/` is retained for reference and tests; its old setup
scripts are not the installation entry point. The unchanged historical
documents retain their original workspace paths and dated observations;
[VALIDATION.md](VALIDATION.md) is the current status index.
