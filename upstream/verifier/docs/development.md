# Development

## Layout

| Path | Contents |
|---|---|
| `cakev/` | the wrapper package: `verify.py` (entry points), `cakeir.py` (schedule → PTX + launch), `volta.py` (run and parse Volta), `result.py` (statuses, codes, hints), `spec.py`, `cuda.py`, `gpu.py` (numerical baseline on the local GPU), `__main__.py` (CLI) |
| `scripts/` | `setup.sh`, `env.sh`, `lint.sh`, `coverage.py` (coverage experiment), `schedules.py` (cake-ir schedule families shared with the tests) |
| `tests/` | pytest suite; `tests/kernels/` holds hand-written correct and broken CUDA candidates |
| `docs/` | these documents and the progress log |
| `third_party/` | `volta`, `cake-ir` (git submodules, pinned, never edited) |
| `build/` | generated outputs, untracked: `.venv/`, `gen/` (CUDA/PTX), `results/`, `logs/` (tool caches stay at their default locations and are gitignored) |

Root files: `README.md`, `pyproject.toml` (package, pinned `dev` tools, pytest and ruff config),
`.gitignore` (also ignores IDE files), `.gitmodules`.

## Scripts

| Script | What it does |
|---|---|
| `scripts/setup.sh` | Idempotent setup: submodules, m4/libz3 (no sudo), venv + editable installs, Volta release build, smoke test |
| `scripts/env.sh` | `source` it: Linux PATH (CUDA 12.8, venv), libz3 paths, `$VOLTA`, `build/` locations |
| `scripts/lint.sh` | ruff, ShellCheck and shfmt; `--fix` rewrites |
| `scripts/coverage.py` | Coverage experiment; writes `build/results/coverage.md` |
| `scripts/evaluate.py` | GPU numerical tests vs Volta, first-block gap, overhead; writes `build/results/evaluation.md` (about 6 min) |
| `scripts/schedules.py` | cake-ir schedule factories and named schedules (imported, not run) |

## Conventions

- Run `bash scripts/lint.sh` and `pytest` before committing.
  - Python: ruff, line length 110 (`pyproject.toml`).
  - Shell: ShellCheck (`-x -P SCRIPTDIR`) and shfmt (`-i 2 -ci -ln bash`), flags in `lint.sh`.
- Git tracks sources only: generators, not generated files; no logs. Everything generated goes to
  `build/`.
- Comments: a short header per file; in pipeline code, one stage comment per block.
- Third-party code stays untouched in `third_party/`.
