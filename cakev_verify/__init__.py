"""CAKE-V: verify cake-ir kernel schedules for equivalence with Volta."""

from .result import Code, Diagnostic, Status, VerifyResult
from .spec import Array, ArrayKind, KernelSpec, Param
def verify(*args, **kwargs):
    from .verify import verify as implementation
    return implementation(*args, **kwargs)

def verify_specs(*args, **kwargs):
    from .verify import verify_specs as implementation
    return implementation(*args, **kwargs)

def acceptance_gate(result):
    return result.passed

def __getattr__(name):
    if name in {"Contract", "acceptance_gate", "verify", "verify_specs"}:
        import importlib
        value = getattr(importlib.import_module(".verify", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(name)
from .volta import Volta

__all__ = [
    "Array",
    "ArrayKind",
    "Code",
    "Contract",
    "Diagnostic",
    "KernelSpec",
    "Param",
    "Status",
    "VerifyResult",
    "Volta",
    "acceptance_gate",
    "verify",
    "verify_specs",
]
