"""The renamed verifier package must also be used by its isolated worker."""
from pathlib import Path
import subprocess
import sys

import numpy as np

from cakev_verify import gpu
from cakev_verify.spec import Array, ArrayKind, KernelSpec, Param


def test_isolated_gpu_worker_uses_the_installed_verifier_module(monkeypatch, tmp_path):
    spec = KernelSpec(
        label="worker-module-regression", ptx=tmp_path / "unused.ptx", entry="kernel",
        block=(1, 1, 1), grid=(1, 1, 1),
        arrays=(Array("Out", 4, 1, ArrayKind.OUT),), params=(Param("ptr", "Out"),),
    )
    output = np.array([3.0], dtype=np.float32)

    def fake_run(command, **kwargs):
        assert command[:3] == [sys.executable, "-m", "cakev_verify.gpu"]
        job = Path(command[3])
        assert (job / "spec.json").is_file() and (job / "inputs.npz").is_file()
        np.savez(job / "outputs.npz", Out=output)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with monkeypatch.context() as patch:
        patch.setattr(gpu.subprocess, "run", fake_run)
        status, arrays, message = gpu.run_isolated(spec, {"Out": np.zeros_like(output)})

    assert status is gpu.GpuStatus.PASS and message == ""
    np.testing.assert_array_equal(arrays["Out"], output)
