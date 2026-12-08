import pytest


def _has_nvcc() -> bool:
    try:
        from cake_ir.cache import CompilerUnavailableError, find_nvcc
    except ImportError:
        return False
    try:
        find_nvcc()
    except CompilerUnavailableError:
        return False
    return True


def _has_gpu() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def pytest_collection_modifyitems(config, items):
    nvcc = _has_nvcc()
    gpu = _has_gpu()
    skip_nvcc = pytest.mark.skip(reason="nvcc not available")
    skip_gpu = pytest.mark.skip(reason="CUDA GPU not available")
    for item in items:
        if "nvcc" in item.keywords and not nvcc:
            item.add_marker(skip_nvcc)
        if "gpu" in item.keywords and not gpu:
            item.add_marker(skip_gpu)


@pytest.fixture
def add_contract():
    from cakev.contracts import load_contract

    return load_contract("f32_add")


@pytest.fixture
def cpu_target():
    """Code generation does not need a GPU; pin a native cake-ir target."""
    from cakev.targets import resolve_target

    return resolve_target("sm_80")
