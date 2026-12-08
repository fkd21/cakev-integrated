"""Numerical baseline: run a KernelSpec's PTX on the local GPU and compare with an oracle.

This is the conventional check that Volta is compared against: random inputs, one launch, an
FP32-tolerance comparison. It uses the CUDA driver API through ctypes (no PyTorch or CuPy); the
driver JIT-compiles the sm_80 PTX for whatever GPU is installed. Each launch runs in a child
process (``python -m cakev_verify.gpu JOB_DIR``), so a hang or a fault cannot take down the caller, and
the child can optionally run under ``compute-sanitizer``.
"""

from __future__ import annotations

import ctypes
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from .spec import Array, ArrayKind, KernelSpec, Param

_NP_DTYPE = {2: np.float16, 4: np.float32, 8: np.float64}
_PTX_CTYPE = {
    "u64": ctypes.c_uint64,
    "s64": ctypes.c_int64,
    "b64": ctypes.c_uint64,
    "u32": ctypes.c_uint32,
    "s32": ctypes.c_int32,
    "b32": ctypes.c_uint32,
    "f32": ctypes.c_float,
    "f64": ctypes.c_double,
}
SANITIZER_EXIT = 86  # child exit code when compute-sanitizer reports an error


class GpuStatus(StrEnum):
    PASS = "PASS"  # every checked output element within tolerance
    FAIL = "FAIL"  # wrong or unwritten output elements
    CRASH = "CRASH"  # CUDA error (e.g. illegal address) or JIT/launch failure
    HANG = "HANG"  # did not finish within the timeout
    SANITIZER = "SANITIZER"  # compute-sanitizer reported an error


@dataclass(frozen=True)
class GpuResult:
    status: GpuStatus
    mismatches: int = 0
    checked: int = 0
    max_abs_err: float = 0.0
    message: str = ""
    runtime_s: float = 0.0

    @property
    def passed(self) -> bool:
        return self.status is GpuStatus.PASS


# ---------------------------------------------------------------------------------------------
# In-process launch (runs inside the child)
# ---------------------------------------------------------------------------------------------


class CudaError(RuntimeError):
    pass


def ptx_param_types(ptx: str, entry: str) -> list[str]:
    """PTX types of ``entry``'s parameters in order, e.g. ["u64", "u64", "u64", "u64", "u64"]."""
    match = re.search(rf"\.entry\s+{re.escape(entry)}\s*\(([^)]*)\)", ptx)
    if match is None:
        raise CudaError(f"entry {entry} not found in PTX")
    return re.findall(r"\.param\s+\.(\w+)", match.group(1))


class _Driver:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check(self.lib.cuInit(0), "cuInit")
        device = ctypes.c_int()
        self.check(self.lib.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        self.check(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), device), "ctx retain")
        self.check(self.lib.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def check(self, code: int, what: str) -> None:
        if code != 0:
            text = ctypes.c_char_p()
            self.lib.cuGetErrorString(code, ctypes.byref(text))
            raise CudaError(f"{what}: {text.value.decode() if text.value else code}")


def launch(spec: KernelSpec, host: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Copy ``host`` arrays to the device, launch ``spec`` once, and return all arrays copied back."""
    drv = _Driver()
    lib, check = drv.lib, drv.check
    ptx_text = spec.ptx.read_text()

    # --- Stage 1: JIT-load the module ---
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    check(lib.cuModuleLoadData(ctypes.byref(module), ctypes.c_char_p(ptx_text.encode() + b"\0")), "load")
    check(lib.cuModuleGetFunction(ctypes.byref(function), module, spec.entry.encode()), "get function")

    # --- Stage 2: device buffers of exactly the declared sizes ---
    device: dict[str, ctypes.c_uint64] = {}
    for array in spec.arrays:
        data = np.ascontiguousarray(host[array.name])
        ptr = ctypes.c_uint64()
        check(lib.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(data.nbytes)), "cuMemAlloc")
        src = data.ctypes.data_as(ctypes.c_void_p)
        check(lib.cuMemcpyHtoD_v2(ptr, src, ctypes.c_size_t(data.nbytes)), "HtoD")
        device[array.name] = ptr

    # --- Stage 3: pack parameters by their PTX types and launch ---
    values = []
    for param, ptx_type in zip(spec.params, ptx_param_types(ptx_text, spec.entry), strict=True):
        ctype = _PTX_CTYPE[ptx_type]
        values.append(device[str(param.value)] if param.kind == "ptr" else ctype(param.value))
    args = (ctypes.c_void_p * len(values))(*(ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values))
    check(lib.cuLaunchKernel(function, *spec.grid, *spec.block, 0, None, args, None), "cuLaunchKernel")
    check(lib.cuCtxSynchronize(), "kernel")

    # --- Stage 4: copy everything back ---
    result = {}
    for array in spec.arrays:
        out = np.empty_like(host[array.name])
        dst = out.ctypes.data_as(ctypes.c_void_p)
        check(lib.cuMemcpyDtoH_v2(dst, device[array.name], ctypes.c_size_t(out.nbytes)), "DtoH")
        result[array.name] = out
    return result


# ---------------------------------------------------------------------------------------------
# Isolated runs and the numerical test
# ---------------------------------------------------------------------------------------------


def _spec_to_json(spec: KernelSpec) -> str:
    data = asdict(spec)
    data["ptx"] = str(spec.ptx)
    return json.dumps(data)


def _spec_from_json(text: str) -> KernelSpec:
    data = json.loads(text)
    return KernelSpec(
        label=data["label"],
        ptx=Path(data["ptx"]),
        entry=data["entry"],
        block=tuple(data["block"]),
        grid=tuple(data["grid"]),
        arrays=tuple(
            Array(a["name"], a["elem_bytes"], a["length"], ArrayKind(a["kind"])) for a in data["arrays"]
        ),
        params=tuple(Param(p["kind"], p["value"]) for p in data["params"]),
    )


def random_inputs(spec: KernelSpec, seed: int) -> dict[str, np.ndarray]:
    """Uniform [-1, 1) inputs; outputs pre-filled with NaN so unwritten elements are detected."""
    rng = np.random.default_rng(seed)
    host = {}
    for array in spec.arrays:
        dtype = _NP_DTYPE[array.elem_bytes]
        if array.kind is ArrayKind.INDEX:
            host[array.name] = np.arange(array.length, dtype=dtype)
        elif array.kind is ArrayKind.OUT:
            host[array.name] = np.full(array.length, np.nan, dtype=dtype)
        else:
            host[array.name] = rng.uniform(-1, 1, array.length).astype(dtype)
    return host


def run_isolated(
    spec: KernelSpec, host: Mapping[str, np.ndarray], *, timeout: float = 30.0, sanitizer: str | None = None
) -> tuple[GpuStatus, dict[str, np.ndarray], str]:
    """Launch in a child process. Returns (status, arrays after the launch, message)."""
    with tempfile.TemporaryDirectory(prefix="cakev-gpu-") as tmp:
        job = Path(tmp)
        (job / "spec.json").write_text(_spec_to_json(spec))
        np.savez(job / "inputs.npz", **host)
        cmd = [sys.executable, "-m", "cakev_verify.gpu", str(job)]
        if sanitizer:
            exe = shutil.which("compute-sanitizer") or "compute-sanitizer"
            cmd = [exe, "--tool", sanitizer, "--error-exitcode", str(SANITIZER_EXIT), *cmd]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return GpuStatus.HANG, {}, f"no result within {timeout:g} s"
        if proc.returncode == SANITIZER_EXIT:
            errors = [line for line in proc.stdout.splitlines() if line.startswith("========= ")]
            return GpuStatus.SANITIZER, {}, "\n".join(errors[:4])
        if proc.returncode != 0:
            return (
                GpuStatus.CRASH,
                {},
                (proc.stderr.strip().splitlines() or ["exit " + str(proc.returncode)])[-1],
            )
        with np.load(job / "outputs.npz") as data:
            return GpuStatus.PASS, {name: data[name] for name in data.files}, ""


def numerical_test(
    spec: KernelSpec,
    oracle: Callable[[Mapping[str, np.ndarray]], Mapping[str, np.ndarray]],
    *,
    seed: int = 0,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    timeout: float = 30.0,
    sanitizer: str | None = None,
) -> GpuResult:
    """One launch on random inputs, compared element-wise with ``oracle(inputs)`` (FP32 tolerances)."""
    host = random_inputs(spec, seed)
    start = time.monotonic()
    status, arrays, message = run_isolated(spec, host, timeout=timeout, sanitizer=sanitizer)
    runtime = time.monotonic() - start
    if status is not GpuStatus.PASS:
        return GpuResult(status, message=message, runtime_s=runtime)

    mismatches, checked, max_err = 0, 0, 0.0
    for name, expected in oracle(host).items():
        got = arrays[name].astype(np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        bad = ~np.isclose(got, expected, rtol=rtol, atol=atol)  # NaN (unwritten) counts as bad
        mismatches += int(bad.sum())
        checked += bad.size
        finite = np.isfinite(got)
        if finite.any():
            max_err = max(max_err, float(np.max(np.abs(got[finite] - expected[finite]))))
    status = GpuStatus.PASS if mismatches == 0 else GpuStatus.FAIL
    message = f"{mismatches}/{checked} elements outside tolerance" if mismatches else ""
    return GpuResult(status, mismatches, checked, max_err, message, runtime)


def _child(job: Path) -> int:
    spec = _spec_from_json((job / "spec.json").read_text())
    with np.load(job / "inputs.npz") as data:
        host = {name: data[name] for name in data.files}
    try:
        arrays = launch(spec, host)
    except CudaError as exc:
        print(f"CUDA error: {exc}", file=sys.stderr)
        return 1
    np.savez(job / "outputs.npz", **arrays)
    return 0


if __name__ == "__main__":
    sys.exit(_child(Path(sys.argv[1])))
