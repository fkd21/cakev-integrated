"""A source-visible three-store local-edit domain, independent of local-repair v1.

This module defines code and legal edits only. It contains no correctness labels,
repair-distance oracle, or lookup of preflight outcomes. The real numerical check
and verifier determine experimental outcomes.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Mapping, Sequence


DOMAIN_VERSION = "cakev.hard-repair/v1"
PARAMETERS = {
    "cut0": (42, 43),
    "cut1": (42, 43),
    "offset1": (41, 42),
    "offset2": (83, 84),
    "cut2": (43, 44),
    "guard": ("lt", "le"),
}
FIELDS = tuple(PARAMETERS)
GUARD_OPERATORS = {"lt": "<", "le": "<="}
SHAPE = 127
THREADS = 128
VECTOR_WIDTH = 1


@dataclass(frozen=True)
class HardRepairParams:
    cut0: int
    cut1: int
    offset1: int
    offset2: int
    cut2: int
    guard: str

    def __post_init__(self):
        for name, allowed in PARAMETERS.items():
            value = getattr(self, name)
            if ((name == "guard" and not isinstance(value, str)) or
                    (name != "guard" and type(value) is not int) or value not in allowed):
                raise ValueError("%s must be one of %s" % (name, allowed))

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in FIELDS}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "HardRepairParams":
        if not isinstance(value, Mapping) or set(value) != set(FIELDS):
            raise ValueError("hard_repair must contain exactly " + ", ".join(FIELDS))
        return cls(**dict(value))

    @property
    def name(self) -> str:
        index = 0
        for field, allowed in PARAMETERS.items():
            index = index * len(allowed) + allowed.index(getattr(self, field))
        return "h%02d" % (index + 1)

    @property
    def metadata_token(self) -> str:
        return DOMAIN_VERSION + "".join(":%s=%s" % (field, getattr(self, field)) for field in FIELDS)


def normalize(value: HardRepairParams | Mapping[str, Any] | None) -> HardRepairParams | None:
    if value is None or isinstance(value, HardRepairParams):
        return value
    return HardRepairParams.from_dict(value)


def identity_rewrites(rewrites: Sequence[str], params: HardRepairParams | Mapping[str, Any] | None) -> tuple[str, ...]:
    params = normalize(params)
    if params is None:
        return tuple(rewrites)
    if rewrites:
        raise ValueError("hard repair cannot be combined with legacy rewrites")
    return (params.metadata_token,)


def all_variants() -> tuple[HardRepairParams, ...]:
    return tuple(HardRepairParams(*values) for values in product(*PARAMETERS.values()))


STARTING_VARIANTS = {
    "case_1": HardRepairParams(43, 43, 41, 84, 44, "lt"),
    "case_2": HardRepairParams(43, 43, 41, 83, 44, "lt"),
}


def starting_variant(case_id: str) -> HardRepairParams:
    try:
        return STARTING_VARIANTS[case_id]
    except KeyError:
        raise ValueError("unknown hard repair case %r" % case_id) from None


def changed_fields(parent: HardRepairParams | Mapping[str, Any], child: HardRepairParams | Mapping[str, Any]) -> tuple[str, ...]:
    parent, child = normalize(parent), normalize(child)
    if parent is None or child is None:
        raise ValueError("a hard repair edit requires two parameter sets")
    return tuple(field for field in FIELDS if getattr(parent, field) != getattr(child, field))


def is_adjacent(parent: HardRepairParams | Mapping[str, Any], child: HardRepairParams | Mapping[str, Any]) -> bool:
    return len(changed_fields(parent, child)) == 1


def neighbors(params: HardRepairParams | Mapping[str, Any]) -> tuple[HardRepairParams, ...]:
    return tuple(node for node in all_variants() if is_adjacent(params, node))


def render_store(params: HardRepairParams | Mapping[str, Any], op: str,
                 inputs: Sequence[str] = ("X", "Y"), output: str = "Out", indent: str = "") -> str:
    params = normalize(params)
    if params is None:
        raise ValueError("hard repair parameters are required")
    if op not in ("add", "mul") or len(inputs) != 2:
        raise ValueError("the three-store domain requires add/mul with two inputs")
    symbol = "+" if op == "add" else "*"
    left, right = inputs

    def store(guard, index):
        return "%sif (%s) %s[%s] = %s[%s] %s %s[%s];" % (
            indent, guard, output, index, left, index, symbol, right, index)

    shifted1, shifted2 = "index + %d" % params.offset1, "index + %d" % params.offset2
    return "\n".join((
        store("index < %d" % params.cut0, "index"),
        store("index < %d && %s < numel" % (params.cut1, shifted1), shifted1),
        store("index < %d && %s %s numel" % (params.cut2, shifted2, GUARD_OPERATORS[params.guard]), shifted2),
    ))


def public_domain(op: str) -> dict[str, Any]:
    if op not in ("add", "mul"):
        raise ValueError("hard repair supports add/mul only")
    symbol = "+" if op == "add" else "*"
    return {
        "schema": DOMAIN_VERSION,
        "shape": SHAPE,
        "schedule": {"threads": THREADS, "vector_width": VECTOR_WIDTH},
        "index_definition": "One CTA with 128 threads and one lane per thread: index = threadIdx.x (0 through 127), numel = 127.",
        "parameters": {field: list(allowed) for field, allowed in PARAMETERS.items() if field != "guard"}
                      | {"guard": dict(GUARD_OPERATORS)},
        "source_template": (
            "if (index < cut0) Out[index] = X[index] %s Y[index];\n"
            "if (index < cut1 && index + offset1 < numel) Out[index + offset1] = X[index + offset1] %s Y[index + offset1];\n"
            "if (index < cut2 && index + offset2 GUARD numel) Out[index + offset2] = X[index + offset2] %s Y[index + offset2];"
            % (symbol, symbol, symbol)
        ),
        "variants": [{"name": node.name, **node.to_dict()} for node in all_variants()],
        "edit_rule": "Name any previously evaluated candidate as parent, then change exactly one parameter to another allowed value. Revisiting an evaluated node reuses its result and costs no new candidate evaluation.",
        "implementation_constraint": "Preserve all three stores and their fixed schedule; identity replacement, extra statements, and legacy rewrites are outside this local repair task.",
    }
