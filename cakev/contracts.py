"""Launch / I-O contracts shared by the compiler, verifier, and agent modules.

A contract fixes everything about a kernel *except* the schedule: the math,
the fixed shape, the argument order, which arguments are inputs/outputs, the
numeric-test settings, and the assumptions handed to the verifier. Contracts
live as JSON in ``cakev/contracts/`` so all three modules read the same file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CONTRACT_DIR = Path(__file__).resolve().parent / "contracts"
CONTRACT_SCHEMA = "cakev.contract/v1"
SUPPORTED_OPS = ("add", "mul")
MAX_THREADS = 1024
VECTOR_WIDTHS = (1, 2, 4)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def diagnostic(
    code: str, severity: str, message: str, path: str = "contract", notes: Sequence[str] = ()
) -> Dict[str, Any]:
    """Diagnostics use the same shape as cake-ir's so the agent sees one format."""
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "path": path,
        "notes": list(notes),
        "source": "cakev",
    }


@dataclass(frozen=True)
class ScheduleParams:
    """The schedule knobs the agent may change for an elementwise kernel."""

    threads: int = 256
    vector_width: int = 4

    @property
    def cta_tile(self) -> int:
        """Elements covered by one CTA (thread block)."""
        return self.threads * self.vector_width

    @property
    def num_warps(self) -> int:
        return max(1, _ceil_div(self.threads, 32))

    def grid(self, numel: int) -> int:
        return _ceil_div(numel, self.cta_tile)

    def to_dict(self) -> Dict[str, int]:
        return {"threads": self.threads, "vector_width": self.vector_width}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ScheduleParams":
        return cls(threads=int(value["threads"]), vector_width=int(value["vector_width"]))


@dataclass(frozen=True)
class ArgSpec:
    name: str
    role: str  # "input" | "output"
    dtype: str
    shape: Tuple[int, ...]
    alignment: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "alignment": self.alignment,
        }


@dataclass(frozen=True)
class KernelContract:
    kernel: str
    description: str
    op: str
    dtype: str
    numel: int
    arguments: Tuple[ArgSpec, ...]
    abi: Mapping[str, Any]
    reference_schedule: ScheduleParams
    schedule_space: Mapping[str, Tuple[int, ...]]
    numeric: Mapping[str, Any]
    verification: Mapping[str, Any]
    timing: Mapping[str, Any]

    # ---- argument views -------------------------------------------------
    @property
    def inputs(self) -> Tuple[str, ...]:
        return tuple(arg.name for arg in self.arguments if arg.role == "input")

    @property
    def output(self) -> str:
        outputs = [arg.name for arg in self.arguments if arg.role == "output"]
        if len(outputs) != 1:
            raise ValueError("contract %s must have exactly one output" % self.kernel)
        return outputs[0]

    @property
    def bytes_moved(self) -> int:
        """Minimum DRAM traffic: every argument read or written once (FP32)."""
        return 4 * self.numel * len(self.arguments)

    # ---- math -----------------------------------------------------------
    def reference(self, *inputs: Any) -> Any:
        """Reference result; works on torch tensors and numpy arrays."""
        if len(inputs) != 2:
            raise ValueError("%s expects two inputs" % self.kernel)
        a, b = inputs
        if self.op == "add":
            return a + b
        if self.op == "mul":
            return a * b
        raise ValueError("unsupported op %s" % self.op)

    # ---- schedules ------------------------------------------------------
    def check_schedule(self, params: ScheduleParams) -> List[Dict[str, Any]]:
        """Contract-level checks; cake-ir's verifier runs separately."""
        result = []
        threads_space = tuple(self.schedule_space.get("threads", ()))
        width_space = tuple(self.schedule_space.get("vector_width", ()))
        if threads_space and params.threads not in threads_space:
            result.append(
                diagnostic(
                    "CAKEV-SCHED001",
                    "error",
                    "threads=%d is outside the searchable space %s"
                    % (params.threads, list(threads_space)),
                    "schedule.threads",
                )
            )
        if width_space and params.vector_width not in width_space:
            result.append(
                diagnostic(
                    "CAKEV-SCHED002",
                    "error",
                    "vector_width=%d is outside the searchable space %s"
                    % (params.vector_width, list(width_space)),
                    "schedule.vector_width",
                )
            )
        return result

    def launch_config(self, params: ScheduleParams) -> Dict[str, Any]:
        grid = params.grid(self.numel)
        return {
            "block": [params.threads, 1, 1],
            "grid": [grid, 1, 1],
            "cta_tile": params.cta_tile,
            "num_ctas": grid,
            "last_cta_elements": self.numel - (grid - 1) * params.cta_tile,
        }

    def aligned_reference_schedule(self, params: ScheduleParams) -> ScheduleParams:
        """Reference schedule whose CTA covers the same elements as ``params``.

        VOLTA compares one CTA at a time, so the reference and the candidate
        must partition the vector into the same CTA tiles. We use the simplest
        reference that matches the tile: the smallest vector width that fits.
        """
        tile = params.cta_tile
        for width in VECTOR_WIDTHS:
            if tile % width == 0 and tile // width <= MAX_THREADS:
                return ScheduleParams(threads=tile // width, vector_width=width)
        raise ValueError("no reference schedule matches CTA tile %d" % tile)

    def ctas_to_check(self, params: ScheduleParams) -> List[int]:
        grid = params.grid(self.numel)
        mode = self.verification.get("ctas_to_check", "first_and_last")
        if mode == "first":
            return [0]
        if mode == "all":
            return list(range(grid))
        return sorted({0, grid - 1})

    def verifier_annotations(self, params: ScheduleParams) -> Dict[str, Any]:
        """Everything the VOLTA adapter needs besides the two PTX files."""
        launch = self.launch_config(params)
        kernel_params = list(self.abi.get("kernel_parameters", [a.name for a in self.arguments]))
        by_name = {arg.name: arg for arg in self.arguments}
        return {
            "kernel": self.kernel,
            "semantics": self.verification.get("semantics", "real"),
            "block_dim": launch["block"],
            "grid_dim": launch["grid"],
            "cta_tile": launch["cta_tile"],
            "ctas_to_check": self.ctas_to_check(params),
            "aliasing": self.abi.get("aliasing", "none"),
            "ptx_parameters": [
                dict(by_name[name].to_dict(), ptx_param_index=index)
                for index, name in enumerate(kernel_params)
            ],
            "inputs": list(self.inputs),
            "outputs": [self.output],
            "scalar_parameters": {},
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": CONTRACT_SCHEMA,
            "kernel": self.kernel,
            "description": self.description,
            "op": self.op,
            "dtype": self.dtype,
            "numel": self.numel,
            "arguments": [arg.to_dict() for arg in self.arguments],
            "abi": dict(self.abi),
            "reference_schedule": self.reference_schedule.to_dict(),
            "schedule_space": {key: list(value) for key, value in self.schedule_space.items()},
            "numeric": dict(self.numeric),
            "verification": dict(self.verification),
            "timing": dict(self.timing),
        }


def validate_contract_dict(value: Mapping[str, Any]) -> List[str]:
    """Return human-readable schema errors (empty list means valid)."""
    errors = []
    if value.get("schema") != CONTRACT_SCHEMA:
        errors.append("schema must be %s" % CONTRACT_SCHEMA)
    for key in ("kernel", "op", "dtype", "numel", "arguments", "abi", "reference_schedule"):
        if key not in value:
            errors.append("missing key %s" % key)
    if errors:
        return errors
    if not str(value["kernel"]).isidentifier():
        errors.append("kernel name must be an identifier")
    if value["op"] not in SUPPORTED_OPS:
        errors.append("op must be one of %s" % (SUPPORTED_OPS,))
    if value["dtype"] != "f32":
        errors.append("only f32 kernels are in scope")
    numel = value["numel"]
    if not isinstance(numel, int) or numel <= 0:
        errors.append("numel must be a positive integer")
    roles = [arg.get("role") for arg in value["arguments"]]
    if roles.count("output") != 1:
        errors.append("exactly one argument must have role 'output'")
    if roles.count("input") != 2:
        errors.append("add/mul contracts need exactly two inputs")
    for arg in value["arguments"]:
        if list(arg.get("shape", [])) != [numel]:
            errors.append("argument %s shape must be [numel]" % arg.get("name"))
        if arg.get("dtype") != value["dtype"]:
            errors.append("argument %s dtype must match the kernel dtype" % arg.get("name"))
    names = [arg.get("name") for arg in value["arguments"]]
    kernel_params = value["abi"].get("kernel_parameters", names)
    if list(kernel_params) != names:
        errors.append("abi.kernel_parameters must list arguments in declaration order")
    expected_launcher = "cake_launch_%s" % value["kernel"]
    if value["abi"].get("launcher") != expected_launcher:
        errors.append("abi.launcher must be %s (cake-ir naming)" % expected_launcher)
    return errors


def contract_from_dict(value: Mapping[str, Any]) -> KernelContract:
    errors = validate_contract_dict(value)
    if errors:
        raise ValueError("invalid contract: " + "; ".join(errors))
    return KernelContract(
        kernel=str(value["kernel"]),
        description=str(value.get("description", "")),
        op=str(value["op"]),
        dtype=str(value["dtype"]),
        numel=int(value["numel"]),
        arguments=tuple(
            ArgSpec(
                name=str(arg["name"]),
                role=str(arg["role"]),
                dtype=str(arg["dtype"]),
                shape=tuple(int(dim) for dim in arg["shape"]),
                alignment=int(arg.get("alignment", 16)),
            )
            for arg in value["arguments"]
        ),
        abi=dict(value["abi"]),
        reference_schedule=ScheduleParams.from_dict(value["reference_schedule"]),
        schedule_space={
            key: tuple(int(item) for item in items)
            for key, items in dict(value.get("schedule_space", {})).items()
        },
        numeric=dict(value.get("numeric", {})),
        verification=dict(value.get("verification", {})),
        timing=dict(value.get("timing", {})),
    )


def available_contracts(directory: Optional[Path] = None) -> List[str]:
    root = directory or CONTRACT_DIR
    return sorted(path.stem for path in root.glob("*.json"))


def load_contract(name: str, directory: Optional[Path] = None) -> KernelContract:
    path = (directory or CONTRACT_DIR) / (name + ".json")
    if not path.is_file():
        raise FileNotFoundError(
            "no contract %s; available: %s" % (name, ", ".join(available_contracts(directory)))
        )
    with path.open("r", encoding="utf-8") as stream:
        return contract_from_dict(json.load(stream))


def resolve_kernel_names(selection: str) -> List[str]:
    """``"all"`` or a comma-separated list of contract names."""
    if selection == "all":
        return available_contracts()
    return [item.strip() for item in selection.split(",") if item.strip()]
