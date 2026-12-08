import argparse
import dataclasses
import itertools
import json
from pathlib import Path

from cakev_agent.backends import load_backends
from cakev_agent.gpu import device_target
from cakev_agent.pipeline import Pipeline
from cakev_agent.workloads import WORKLOADS

BACKENDS = {"ptx": "stub", "gpu": "torch", "equivalence": "stub"}
STATIC_SHARED_MEMORY_BYTES = 48 * 1024


def gemm_grid() -> list[dict[str, int]]:
    # Power-of-two tiles with at least one warp and at most 1024 threads per block, and
    # tile_k slices that fit in static shared memory. Smaller blocks and slices are legal but
    # slow enough to dominate the sweep time without being plausible optima.
    powers = [2**exponent for exponent in range(11)]
    grid = []
    for tile_m, tile_n, tile_k in itertools.product(powers, powers, powers[2:10]):
        threads = tile_m * tile_n
        shared_bytes = 4 * tile_k * (tile_m + tile_n)
        if 32 <= threads <= 1024 and shared_bytes <= STATIC_SHARED_MEMORY_BYTES:
            grid.append({"tile_m": tile_m, "tile_n": tile_n, "tile_k": tile_k})
    return grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", default="f32_gemm")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    workload = dataclasses.replace(WORKLOADS[args.workload], target=device_target())
    pipeline = Pipeline(workload, load_backends(BACKENDS), args.out_dir / "cache")
    results_path = args.out_dir / "sweep.jsonl"
    done = set()
    if results_path.exists():
        done = {json.dumps(json.loads(line)["params"], sort_keys=True) for line in results_path.read_text().splitlines()}
    grid = gemm_grid()
    print("sweeping %d schedules on %s (%d already done)" % (len(grid), workload.target, len(done)), flush=True)
    for params in grid:
        if json.dumps(params, sort_keys=True) in done:
            continue
        key = workload.build(params).digest[:12]
        stages = pipeline.run(params, args.out_dir / "candidates" / key, None).stages
        failed = next(
            (name for name in ("verify", "lower", "compile", "numeric") if stages[name].status.value != "passed"),
            None,
        )
        record = {
            "params": params,
            "first_unpassed_stage": failed,
            "numeric": stages["numeric"].to_dict(),
        }
        with results_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(params, failed, stages["numeric"].metrics.get("speedup_vs_reference"), flush=True)


if __name__ == "__main__":
    main()
