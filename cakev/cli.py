"""Command line: ``python -m cakev <command>``.

doctor   environment report (GPU, nvcc, PTX ISA, resolved target)
export   one candidate -> IR, CUDA, PTX, shared library
check    export + FP32 numeric test on the GPU
mutants  every rewrite on the reference schedule: expected vs observed outcomes
bench    numeric + timing for every schedule in the contract's space
demo     run the A/B/C search loop with a proposer and a verifier (one or more seeds)
report   tables and figures from the results of mutants, bench and demo
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .contracts import ScheduleParams, load_contract, resolve_kernel_names


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def _params(args: argparse.Namespace, contract) -> ScheduleParams:
    reference = contract.reference_schedule
    return ScheduleParams(
        threads=args.threads if args.threads is not None else reference.threads,
        vector_width=args.vector_width if args.vector_width is not None else reference.vector_width,
    )


def _table(rows: List[Dict[str, Any]], columns: Sequence[str]) -> str:
    widths = {col: max([len(col)] + [len(str(row.get(col, ""))) for row in rows]) for col in columns}
    lines = ["  ".join(col.ljust(widths[col]) for col in columns)]
    lines.append("  ".join("-" * widths[col] for col in columns))
    for row in rows:
        lines.append("  ".join(str(row.get(col, "")).ljust(widths[col]) for col in columns))
    return "\n".join(lines)


# ---- commands ------------------------------------------------------------------


def _cake_ir_source() -> Optional[str]:
    """The cake-ir version and, for a git install, the commit it was built from."""
    try:
        from importlib import metadata

        dist = metadata.distribution("cake-ir")
        commit = None
        direct = dist.read_text("direct_url.json")
        if direct:
            commit = json.loads(direct).get("vcs_info", {}).get("commit_id")
        return dist.version + ("@" + commit if commit else "")
    except Exception:  # noqa: BLE001 - informational only
        return None


def environment(target_name: Optional[str]) -> Dict[str, Any]:
    """What a results folder needs to be reproducible: software, GPU, target."""
    from datetime import datetime, timezone

    from cake_ir.cache import CompilerUnavailableError, find_nvcc, nvcc_version

    from .targets import gpu_capability, is_dev_target, resolve_target

    report: Dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "cake_ir": _cake_ir_source(),
    }
    try:
        import torch

        report["torch"] = torch.__version__
        report["torch_cuda"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            report["gpu"] = torch.cuda.get_device_name()
            report["capability"] = gpu_capability()
    except ImportError:
        report["torch"] = None
    try:
        nvcc = find_nvcc()
        report["nvcc"] = str(nvcc)
        report["nvcc_version"] = nvcc_version(nvcc).splitlines()[-1]
    except CompilerUnavailableError as exc:
        report["nvcc"] = None
        report["nvcc_error"] = str(exc)
    target = resolve_target(target_name)
    report["target"] = target.name
    report["target_is_dev_only"] = is_dev_target(target.name)
    return report


def _write_environment(out: Path, args: argparse.Namespace) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = environment(args.target)
    payload["argv"] = sys.argv[1:]
    (out / "env.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _seeds(text: str) -> List[int]:
    """``"3"`` -> [3], ``"0-4"`` -> [0..4], ``"0,2,5"`` -> [0, 2, 5]."""
    seeds: List[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-", 1)
            seeds.extend(range(int(low), int(high) + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise argparse.ArgumentTypeError("no seeds in %r" % text)
    return seeds


def cmd_doctor(args: argparse.Namespace) -> int:
    from .targets import resolve_target

    report = environment(args.target)
    target = resolve_target(args.target)
    if report.get("nvcc"):
        from .export import export_candidate

        contract = load_contract("f32_add")
        exported = export_candidate(
            contract,
            contract.reference_schedule,
            target=target,
            out_dir=Path(args.out),
            build_library=False,
        )
        report["probe_export_ok"] = exported.ok
        report["ptx_isa"] = (exported.ptx or {}).get("isa_version")
        report["probe_diagnostics"] = exported.diagnostics
    _print_json(report)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .export import export_candidate

    contract = load_contract(args.kernel)
    result = export_candidate(
        contract,
        _params(args, contract),
        args.rewrite,
        target=args.target,
        out_dir=args.out,
        emit_ptx=not args.no_ptx,
        build_library=not args.no_library,
    )
    _print_json(result.to_dict())
    return 0 if result.ok else 1


def cmd_check(args: argparse.Namespace) -> int:
    from .runtime import load_runtime

    from .export import export_candidate
    from .numeric import numeric_check

    contract = load_contract(args.kernel)
    result = export_candidate(
        contract, _params(args, contract), args.rewrite, target=args.target, out_dir=args.out
    )
    payload: Dict[str, Any] = {"export": result.to_dict()}
    if result.ok:
        runtime = load_runtime(result.kernel_ir, result.artifact)
        payload["numeric"] = numeric_check(runtime, contract).to_dict()
    _print_json(payload)
    return 0 if result.ok and payload["numeric"]["passed"] else 1


def cmd_mutants(args: argparse.Namespace) -> int:
    from .runtime import load_runtime

    from .export import export_candidate
    from .numeric import numeric_check
    from .rewrites import REWRITES

    rows = []
    for name in resolve_kernel_names(args.kernel):
        contract = load_contract(name)
        params = contract.reference_schedule
        for rewrite_name in [None] + sorted(REWRITES):
            rewrites = [] if rewrite_name is None else [rewrite_name]
            rewrite = None if rewrite_name is None else REWRITES[rewrite_name]
            exported = export_candidate(
                contract, params, rewrites, target=args.target, out_dir=Path(args.out) / "export"
            )
            row: Dict[str, Any] = {
                "kernel": name,
                "rewrite": rewrite_name or "(reference)",
                "correct": True if rewrite is None else rewrite.correct,
                "export_ok": exported.ok,
                "expected_numeric": "pass" if rewrite is None else rewrite.expected_numeric,
                "expected_verifier": "equivalent" if rewrite is None else rewrite.expected_verifier,
            }
            if exported.ok:
                report = numeric_check(load_runtime(exported.kernel_ir, exported.artifact), contract)
                row["numeric"] = "pass" if report.passed else "fail"
                row["mismatches"] = report.mismatches
                row["unwritten"] = report.unwritten
            else:
                row["numeric"] = "n/a"
                row["errors"] = [item["code"] for item in exported.errors]
            row["as_expected"] = row["numeric"] == row["expected_numeric"]
            rows.append(row)
    print(
        _table(
            rows,
            ["kernel", "rewrite", "correct", "expected_numeric", "numeric", "mismatches",
             "expected_verifier", "as_expected"],
        )
    )
    out = Path(args.out)
    _write_environment(out, args)
    (out / "mutants.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("\nwrote %s" % (out / "mutants.json"))
    return 0 if all(row["as_expected"] for row in rows) else 1


def cmd_bench(args: argparse.Namespace) -> int:
    from .runtime import load_runtime

    from .export import export_candidate
    from .numeric import make_inputs, numeric_check
    from .timing import benchmark

    import torch

    rows = []
    for name in resolve_kernel_names(args.kernel):
        contract = load_contract(name)
        inputs = make_inputs(contract)
        output = torch.empty(contract.numel, device="cuda", dtype=torch.float32)
        pointers = {**inputs, contract.output: output}
        stream = torch.cuda.current_stream()
        for threads in contract.schedule_space["threads"]:
            for width in contract.schedule_space["vector_width"]:
                params = ScheduleParams(threads, width)
                exported = export_candidate(
                    contract, params, target=args.target, out_dir=Path(args.out) / "export"
                )
                row: Dict[str, Any] = {
                    "kernel": name,
                    "threads": threads,
                    "vector_width": width,
                    "cta_tile": params.cta_tile,
                    "export_ok": exported.ok,
                }
                if exported.ok:
                    runtime = load_runtime(exported.kernel_ir, exported.artifact)
                    row["numeric"] = "pass" if numeric_check(runtime, contract, inputs=inputs).passed else "fail"
                    timing = benchmark(
                        lambda: runtime.launch(pointers, {}, stream=stream),
                        warmup=int(contract.timing.get("warmup", 20)),
                        iterations=args.iterations or int(contract.timing.get("iterations", 200)),
                        flush_l2=not args.warm_l2,
                        bytes_moved=contract.bytes_moved,
                    )
                    row.update(
                        {
                            "median_us": round(timing.median_us, 2),
                            "p10_us": round(timing.p10_us, 2),
                            "p90_us": round(timing.p90_us, 2),
                            "gbps": round(timing.effective_gbps or 0.0, 1),
                            "device": timing.device.get("name"),
                        }
                    )
                rows.append(row)
    columns = ["kernel", "threads", "vector_width", "cta_tile", "numeric", "median_us",
               "p10_us", "p90_us", "gbps"]
    print(_table(rows, columns))
    out = Path(args.out)
    _write_environment(out, args)
    with (out / "bench.csv").open("w", newline="", encoding="utf-8") as stream_csv:
        writer = csv.DictWriter(stream_csv, fieldnames=columns + ["export_ok", "device"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (out / "bench.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("\nwrote %s and bench.json" % (out / "bench.csv"))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .agent_api import RandomProposer, ReplayProposer
    from .pipeline import Pipeline, run_search
    from .report import aggregate_runs
    from .verifier_api import make_verifier

    verifier = make_verifier(args.verifier, args.verifier_cmd)
    if args.verifier == "label-oracle":
        print("NOTE: label-oracle is a test-only stand-in for VOLTA; do not report its numbers.\n")
    out = Path(args.out)
    _write_environment(out, args)
    configs = [item.strip().upper() for item in args.configs.split(",") if item.strip()]
    replay = args.proposer.startswith("replay:")
    seeds: List[Optional[int]] = [None] if replay else list(_seeds(args.seeds or str(args.seed)))
    summaries = []
    for seed in seeds:
        run_dir = out if seed is None else out / ("seed%d" % seed)
        for name in resolve_kernel_names(args.kernel):
            contract = load_contract(name)
            for config in configs:
                # Every config gets a fresh proposer with the same seed, so a
                # feedback-blind proposer sends A, B and C the same candidates.
                if replay:
                    proposer = ReplayProposer.from_jsonl(args.proposer.split(":", 1)[1])
                else:
                    proposer = RandomProposer(seed=seed, p_rewrite=args.p_rewrite)
                pipeline = Pipeline(
                    contract, config, verifier, target=args.target, out_dir=out / "build"
                )
                summary = run_search(
                    pipeline, proposer, args.budget,
                    log_path=run_dir / ("%s_%s.jsonl" % (name, config)),
                )
                summary["seed"] = seed
                summaries.append(summary)
                print("seed=%s kernel=%s config=%s accepted=%s incorrect=%s"
                      % (seed, name, config, summary["accepted"], summary["incorrect_acceptances"]))
    columns = ["kernel", "config", "seed", "budget", "accepted", "incorrect_acceptances",
               "verified_fraction_of_accepted", "iterations_to_first_verified",
               "verification_gating_s", "reference_export_s", "best_valid_latency_us"]
    rounded = [
        {key: (round(value, 3) if isinstance(value, float) else value) for key, value in row.items()}
        for row in summaries
    ]
    print()
    print(_table(rounded, columns))
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    aggregated = aggregate_runs(summaries)
    (out / "aggregate.json").write_text(json.dumps(aggregated, indent=2) + "\n", encoding="utf-8")
    if len(seeds) > 1:
        print("\nmean (std) over %d seeds" % len(seeds))
        print(_table(
            [row["display"] for row in aggregated],
            ["kernel", "config", "runs", "accepted", "incorrect_acceptances",
             "verified_fraction_of_accepted", "iterations_to_first_verified",
             "verification_gating_s", "best_valid_latency_us"],
        ))
    print("\nwrote %s, aggregate.json (per-candidate logs: seed*/*.jsonl)" % (out / "summary.json"))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .report import write_report

    path = write_report(Path(args.results), Path(args.out) if args.out else None)
    print("wrote %s" % path)
    return 0


# ---- parser ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cakev", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default=None, help="exact target, e.g. sm_80 (default: auto)")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor")
    doctor.add_argument("--out", default="build/doctor")

    def candidate_args(p: argparse.ArgumentParser, default_out: str) -> None:
        p.add_argument("--kernel", default="f32_add")
        p.add_argument("--threads", type=int)
        p.add_argument("--vector-width", type=int)
        p.add_argument("--rewrite", action="append", default=[])
        p.add_argument("--out", default=default_out)

    export = sub.add_parser("export")
    candidate_args(export, "build/export")
    export.add_argument("--no-ptx", action="store_true")
    export.add_argument("--no-library", action="store_true")

    check = sub.add_parser("check")
    candidate_args(check, "build/export")

    mutants = sub.add_parser("mutants")
    mutants.add_argument("--kernel", default="all")
    mutants.add_argument("--out", default="results/mutants")

    bench = sub.add_parser("bench")
    bench.add_argument("--kernel", default="all")
    bench.add_argument("--iterations", type=int)
    bench.add_argument("--warm-l2", action="store_true")
    bench.add_argument("--out", default="results/bench")

    demo = sub.add_parser("demo")
    demo.add_argument("--kernel", default="all")
    demo.add_argument("--configs", default="A,B,C")
    demo.add_argument("--budget", type=int, default=24)
    demo.add_argument("--proposer", default="random", help="random | replay:<file.jsonl>")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--seeds", help="several proposer seeds, e.g. 0-4 or 0,3,7 (overrides --seed)")
    demo.add_argument("--p-rewrite", type=float, default=0.5)
    demo.add_argument("--verifier", choices=("none", "label-oracle", "cmd"), default="none")
    demo.add_argument("--verifier-cmd", help="adapter command; {job} is the job JSON path")
    demo.add_argument("--out", default="results/demo")

    report = sub.add_parser("report")
    report.add_argument("--results", default="results",
                        help="folder holding mutants/, bench/ and demo/ from the commands above")
    report.add_argument("--out", help="output folder (default: <results>/report)")
    return parser


COMMANDS = {
    "doctor": cmd_doctor,
    "export": cmd_export,
    "check": cmd_check,
    "mutants": cmd_mutants,
    "bench": cmd_bench,
    "demo": cmd_demo,
    "report": cmd_report,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
