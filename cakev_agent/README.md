# cakev modules

See [`upstream/agent/docs/design.md`](../upstream/agent/docs/design.md) for the
original module design and the [project README](../README.md) for the integrated
repair experiments.

| File | Contents |
|---|---|
| `workloads.py` | `Workload` and its subclasses `ElementwiseWorkload` and `GemmWorkload`: tunable parameters, parameters → `cake-ir` Kernel, GPU inputs, reference result and comparison |
| `types.py` | `Status` and `StageResult`, the result format shared by all stages and external modules |
| `backends.py` | External module interfaces `PtxExporter`, `GpuEvaluator` and `EquivalenceChecker`; stub implementations and the `REGISTRY` |
| `pipeline.py` | The candidate stage pipeline: verify → lower → compile → ptx → numeric → equivalence |
| `policy.py` | The only place that reads the arm: the gate (`accept`), visible stages, feedback contents and the per-arm verification rules in the prompt |
| `store.py` | Run directory, ledger, candidate records, publishing to `public/` and path confinement |
| `server.py` | The MCP server and its 7 tools; `python -m cakev_agent.server --run-dir <dir>` |
| `launch.py` | Creates the run directory and starts Codex or Claude Code |
| `metrics.py` | Computes metrics from the ledger; `python -m cakev_agent.metrics <run_dir>` |

## Adding an external module

1. Implement the matching Protocol in `backends.py`. Return a `StageResult` whose `artifacts` name only files inside `out_dir`.
2. Add one entry to `REGISTRY`, for example `"equivalence": {"stub": ..., "volta": VoltaChecker}`.
3. Select it at launch: `python -m cakev_agent.launch ... --equivalence volta`.
