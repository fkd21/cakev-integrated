# Progress log

Newest first. The same log, with more context, is kept in the shared progress doc.

| Date | Change |
|---|---|
| 2026-11-15 | `docs/interface.md` for teammates; clear ERROR when Volta cannot start (missing `env.sh`) |
| 2026-11-11 | Evaluation: GPU numerical baseline (`cakev/gpu.py`), A/B table vs Volta over 17 candidates, first-block gap experiment, verification overhead; `docs/results.md` |
| 2026-11-10 | Repo layout cleanup: `third_party/` for submodules, `build/` for everything generated, `docs/`, single `scripts/setup.sh`; config files folded into `pyproject.toml` and `lint.sh` flags |
| 2026-11-10 | `cakev` wrapper (verify API, JSON, acceptance gate), 21-case coverage experiment, 33-test suite with broken candidates |
| 2026-11-10 | Style tooling (ruff, ShellCheck, shfmt), pinned dev requirements, stage comments |
| 2026-11-10 | Repo initialized; volta (`c091559`) and cake-ir (`b0fc98a`) as submodules |
| 2026-11-10 | First Volta runs on cake-ir PTX (elementwise, 8 runs) |
| 2026-11-10 | cake-ir f32_add lowered to CUDA and PTX; cake-ir tests 30/30 |
| 2026-11-10 | Volta built (after adding m4, libz3); reduction suite 7/7 |
| 2026-11-10 | WSL survey, Python venv, repos cloned |

## Next

- Shape-point policy for contracts (which N per bucket, always a tail shape).
- Wire `cakev.verify` into the CAKE-V agent loop as the acceptance gate.
- After the progress report: multi-CTA comparison in Volta.
- cake-ir's `gpu_smoke.py` needs an exact sm_80 GPU (A100) and PyTorch; the local numerical baseline
  covers correctness on the RTX 3050 meanwhile.
