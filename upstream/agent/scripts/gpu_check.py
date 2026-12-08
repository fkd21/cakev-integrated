import dataclasses
import json
import sys
from pathlib import Path

import torch

from cakev_agent.backends import load_backends
from cakev_agent.gpu import device_target
from cakev_agent.pipeline import Pipeline
from cakev_agent.types import Status
from cakev_agent.workloads import WORKLOADS

ELEMENTWISE = [
    {"block_threads": 256, "num_warps": 8, "vector_width": 4, "alignment": 16},
    {"block_threads": 128, "num_warps": 4, "vector_width": 4, "alignment": 16},
    {"block_threads": 256, "num_warps": 8, "vector_width": 1, "alignment": 4},
]
GEMM = [
    {"tile_m": 16, "tile_n": 16, "tile_k": 16},
    {"tile_m": 32, "tile_n": 32, "tile_k": 32},
    {"tile_m": 8, "tile_n": 32, "tile_k": 32},
    {"tile_m": 32, "tile_n": 8, "tile_k": 32},
    {"tile_m": 16, "tile_n": 64, "tile_k": 16},
]
SCHEDULES = {"f32_add": ELEMENTWISE, "f32_relu": ELEMENTWISE, "f32_gemm": GEMM}
BACKENDS = {"ptx": "stub", "gpu": "torch", "equivalence": "stub"}


def main() -> None:
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available")
    print("device:", torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    work_dir = Path(sys.argv[1]).resolve()
    results = []
    for name, schedules in SCHEDULES.items():
        workload = dataclasses.replace(WORKLOADS[name], target=device_target())
        pipeline = Pipeline(workload, load_backends(BACKENDS), work_dir / "cache")
        for index, params in enumerate(schedules):
            numeric = pipeline.run(params, work_dir / name / str(index), None).stages["numeric"]
            codes = [item["code"] for item in numeric.diagnostics]
            results.append({"workload": name, "params": params, "status": numeric.status.value, "codes": codes, **numeric.metrics})
    for result in results:
        print(json.dumps(result))
    passed = sum(result["status"] == Status.PASSED.value for result in results)
    # A launch refused for lack of resources depends on the architecture's register allocation;
    # only a kernel that ran and produced wrong output is a correctness failure.
    wrong = [result for result in results if "NUMERIC_MISMATCH" in result["codes"]]
    print("%d/%d schedules match the reference; %d produced wrong output" % (passed, len(results), len(wrong)))
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
