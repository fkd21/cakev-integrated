"""Shared fixtures. Tests that need nvcc or the Volta binary are skipped when those are missing."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from cakev_verify import Volta
from cakev_verify.cuda import compile_ptx

ROOT = Path(__file__).resolve().parents[1]
KERNELS = Path(__file__).resolve().parent / "kernels"
sys.path.insert(0, str(ROOT / "scripts"))  # schedule factories shared with scripts/coverage.py

# Volta must actually start: it links libz3, which scripts/env.sh puts on LD_LIBRARY_PATH.
requires_toolchain = pytest.mark.skipif(
    shutil.which("nvcc") is None or not Volta.from_env().runnable,
    reason="needs nvcc and a runnable Volta: run scripts/setup.sh, then `source scripts/env.sh`",
)


@pytest.fixture(scope="session")
def work_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("cakev")


@pytest.fixture(scope="session")
def add_variants_ptx(work_dir) -> Path:
    """tests/kernels/add_variants.cu compiled once per session."""
    return compile_ptx(KERNELS / "add_variants.cu", work_dir / "add_variants.ptx")
