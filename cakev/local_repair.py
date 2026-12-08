"""A finite, source-visible local repair domain for the two-store experiment.

This module describes candidates and legal edits, not their correctness. GPU
tests and the real verifier must supply all experimental outcome labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Mapping, Sequence


DOMAIN_VERSION = "cakev.local-repair/v1"
VALUES = (63, 64, 65)
GUARDS = ("lt", "le")
GUARD_OPERATORS = {"lt": "<", "le": "<="}
SHAPE = 127
THREADS = 128
VECTOR_WIDTH = 1
FIELDS = ("cut", "offset", "guard")


@dataclass(frozen=True)
class LocalRepairParams:
    cut: int
    offset: int
    guard: str

    def __post_init__(self):
        for name in ("cut", "offset"):
            value = getattr(self, name)
            if type(value) is not int or value not in VALUES:
                raise ValueError("%s must be one of %s" % (name, VALUES))
        if not isinstance(self.guard, str) or self.guard not in GUARDS:
            raise ValueError("guard must be 'lt' (<) or 'le' (<=)")

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in FIELDS}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LocalRepairParams":
        if not isinstance(value, Mapping) or set(value) != set(FIELDS):
            raise ValueError("local_repair must contain exactly cut, offset, and guard")
        return cls(**dict(value))

    @property
    def name(self) -> str:
        """Neutral, stable name; the parameters and source remain visible."""
        index = VALUES.index(self.cut) * 6 + VALUES.index(self.offset) * 2 + GUARDS.index(self.guard)
        return "v%02d" % (index + 1)

    @property
    def metadata_token(self) -> str:
        # Put the parameters in the existing IR metadata/digest and cache key.
        # This is an internal identity tag, not a selectable legacy rewrite.
        return "%s:cut=%d:offset=%d:guard=%s" % (DOMAIN_VERSION, self.cut, self.offset, self.guard)


def normalize(value: LocalRepairParams | Mapping[str, Any] | None) -> LocalRepairParams | None:
    if value is None or isinstance(value, LocalRepairParams):
        return value
    return LocalRepairParams.from_dict(value)


def identity_rewrites(rewrites: Sequence[str], params: LocalRepairParams | Mapping[str, Any] | None) -> tuple[str, ...]:
    """Identity-only metadata passed to build_kernel and candidate_id."""
    params = normalize(params)
    if params is None:
        return tuple(rewrites)
    if rewrites:
        raise ValueError("local repair cannot be combined with legacy rewrites")
    return (params.metadata_token,)


def all_variants() -> tuple[LocalRepairParams, ...]:
    return tuple(LocalRepairParams(*values) for values in product(VALUES, VALUES, GUARDS))


STARTING_VARIANTS = {
    "case_1": LocalRepairParams(65, 64, "lt"),
    "case_2": LocalRepairParams(65, 64, "le"),
}


def starting_variant(case_id: str) -> LocalRepairParams:
    try:
        return STARTING_VARIANTS[case_id]
    except KeyError:
        raise ValueError("unknown local repair case %r" % case_id) from None


def changed_fields(parent: LocalRepairParams | Mapping[str, Any], child: LocalRepairParams | Mapping[str, Any]) -> tuple[str, ...]:
    parent, child = normalize(parent), normalize(child)
    if parent is None or child is None:
        raise ValueError("a local edit requires two parameter sets")
    return tuple(name for name in FIELDS if getattr(parent, name) != getattr(child, name))


def is_adjacent(parent: LocalRepairParams | Mapping[str, Any], child: LocalRepairParams | Mapping[str, Any]) -> bool:
    """One field changes to any other allowed value, including 63 -> 65."""
    return len(changed_fields(parent, child)) == 1


def neighbors(params: LocalRepairParams | Mapping[str, Any]) -> tuple[LocalRepairParams, ...]:
    return tuple(other for other in all_variants() if is_adjacent(params, other))


def render_store(params: LocalRepairParams | Mapping[str, Any], op: str,
                 inputs: Sequence[str] = ("X", "Y"), output: str = "Out", indent: str = "") -> str:
    """Render both stores; guard semantics are visible rather than label-coded."""
    params = normalize(params)
    if params is None:
        raise ValueError("local repair parameters are required")
    if op not in ("add", "mul") or len(inputs) != 2:
        raise ValueError("the two-store domain requires add/mul with two inputs")
    symbol = "+" if op == "add" else "*"
    left, right = inputs
    shifted = "index + %d" % params.offset
    return (
        "%sif (index < %d) %s[index] = %s[index] %s %s[index];\n"
        "%sif (index < %d && %s %s numel) %s[%s] = %s[%s] %s %s[%s];"
    ) % (indent, params.cut, output, left, symbol, right,
         indent, params.cut, shifted, GUARD_OPERATORS[params.guard], output, shifted,
         left, shifted, symbol, right, shifted)


def public_domain(op: str) -> dict[str, Any]:
    if op not in ("add", "mul"):
        raise ValueError("local repair supports add/mul only")
    symbol = "+" if op == "add" else "*"
    return {
        "schema": DOMAIN_VERSION,
        "shape": SHAPE,
        "schedule": {"threads": THREADS, "vector_width": VECTOR_WIDTH},
        "index_definition": "One CTA with 128 threads and one lane per thread: index = threadIdx.x (0 through 127), numel = 127.",
        "parameters": {"cut": list(VALUES), "offset": list(VALUES), "guard": dict(GUARD_OPERATORS)},
        "source_template": (
            "if (index < cut) Out[index] = X[index] %s Y[index];\n"
            "if (index < cut && index + offset GUARD numel) "
            "Out[index + offset] = X[index + offset] %s Y[index + offset];" % (symbol, symbol)
        ),
        "variants": [{"name": variant.name, **variant.to_dict()} for variant in all_variants()],
        "edit_rule": "Name any previously evaluated candidate as parent, then change exactly one parameter to another allowed value. Revisiting an evaluated node reuses its result and costs no new candidate evaluation.",
        "implementation_constraint": "Preserve this two-store template and its fixed schedule; identity and legacy rewrites are outside this local repair task.",
    }
