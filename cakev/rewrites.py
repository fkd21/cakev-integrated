"""Bounded code rewrites: correct transformations and intentionally incorrect variants.

cake-ir lowers schedules deterministically, so changing schedule parameters
alone cannot introduce a semantic bug. To give the verifier something to
catch, candidates may also request named rewrites of the store statement in
the generated kernel. Some rewrites are semantically correct, some are not.

``correct`` is ground truth for evaluation (incorrect acceptances). It must
never be shown to the agent; the agent only sees ``summary``.

``expected_numeric`` is what the FP32 numeric test should observe with
standard-normal inputs and a NaN-poisoned output buffer; tests assert it.
``expected_verifier`` is what a sound verifier should report.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

from .contracts import diagnostic

_OP_SYMBOL = {"add": "+", "mul": "*"}


@dataclass(frozen=True)
class StoreParts:
    """``if (guard) target = value; extra`` inside the per-lane loop."""

    guard: str
    target: str
    value: str
    extra: str = ""

    def render(self, indent: str) -> str:
        line = "%sif (%s) %s = %s;" % (indent, self.guard, self.target, self.value)
        if self.extra:
            line += "\n%s%s" % (indent, self.extra)
        return line


@dataclass(frozen=True)
class RewriteContext:
    op: str
    inputs: Tuple[str, ...]
    output: str

    def value_at(self, index: str, swap: bool = False, same_operand: bool = False) -> str:
        a, b = self.inputs
        if swap:
            a, b = b, a
        if same_operand:
            b = a
        return "%s[%s] %s %s[%s]" % (a, index, _OP_SYMBOL[self.op], b, index)


@dataclass(frozen=True)
class Rewrite:
    name: str
    category: str  # "value" | "guard" | "extra"; at most one rewrite per category
    correct: bool
    expected_numeric: str  # "pass" | "fail"
    expected_verifier: str  # a cakev.verifier_api.Verdict value
    summary: str
    apply: Callable[[StoreParts, RewriteContext], StoreParts]


def _commute(parts: StoreParts, ctx: RewriteContext) -> StoreParts:
    return replace(parts, value=ctx.value_at("index", swap=True))


def _scale_roundtrip(parts: StoreParts, ctx: RewriteContext) -> StoreParts:
    a, b = ctx.inputs
    if ctx.op == "add":
        value = "((%s[index] * 2.0f) + (%s[index] * 2.0f)) * 0.5f" % (a, b)
    else:
        value = "(%s[index] * 2.0f) * (%s[index] * 0.5f)" % (a, b)
    return replace(parts, value=value)


def _wrong_operand(parts: StoreParts, ctx: RewriteContext) -> StoreParts:
    return replace(parts, value=ctx.value_at("index", same_operand=True))


def _value_trap(parts: StoreParts, ctx: RewriteContext) -> StoreParts:
    # 1024 is ~1000 standard deviations out, so standard-normal test inputs never hit it.
    trap = "(%s[index] == 1024.0f ? 0.0f : (%s))" % (ctx.inputs[0], parts.value)
    return replace(parts, value=trap)


def _tail_drop(parts: StoreParts, ctx: RewriteContext) -> StoreParts:
    return replace(parts, guard="index < numel - 1")


def _tail_overrun(parts: StoreParts, ctx: RewriteContext) -> StoreParts:
    return replace(parts, guard="index <= numel")


def _dup_store_race(parts: StoreParts, ctx: RewriteContext) -> StoreParts:
    shifted = parts.value.replace("[index]", "[index + 1]")
    extra = "if (index + 1 < numel) %s[index + 1] = %s;" % (ctx.output, shifted)
    return replace(parts, extra=extra)


REWRITES: Dict[str, Rewrite] = {
    rewrite.name: rewrite
    for rewrite in (
        Rewrite(
            "commute",
            "value",
            True,
            "pass",
            "equivalent",
            "swap the two operands of the elementwise op",
            _commute,
        ),
        Rewrite(
            "scale_roundtrip",
            "value",
            True,
            "pass",
            "equivalent",
            "scale operands by powers of two and undo the scaling",
            _scale_roundtrip,
        ),
        Rewrite(
            "wrong_operand",
            "value",
            False,
            "fail",
            "inequivalent",
            "reuse the first operand for both inputs",
            _wrong_operand,
        ),
        Rewrite(
            "value_trap",
            "value",
            False,
            "pass",
            "inequivalent",
            "special-case X == 1024 to return 0",
            _value_trap,
        ),
        Rewrite(
            "tail_drop",
            "guard",
            False,
            "fail",
            "inequivalent",
            "tighten the bounds guard to index < numel - 1",
            _tail_drop,
        ),
        Rewrite(
            "tail_overrun",
            "guard",
            False,
            "pass",
            "out_of_bounds",
            "relax the bounds guard to index <= numel",
            _tail_overrun,
        ),
        Rewrite(
            "dup_store_race",
            "extra",
            False,
            "pass",
            "race",
            "also store the neighbouring element (index + 1)",
            _dup_store_race,
        ),
    )
}


def check_rewrites(names: Sequence[str], op: str) -> List[dict]:
    result = []
    seen: Dict[str, str] = {}
    for name in names:
        rewrite = REWRITES.get(name)
        if rewrite is None:
            result.append(
                diagnostic(
                    "CAKEV-RW001",
                    "error",
                    "unknown rewrite %r" % name,
                    "rewrites",
                    notes=("available: %s" % ", ".join(sorted(REWRITES)),),
                )
            )
            continue
        if rewrite.category in seen:
            result.append(
                diagnostic(
                    "CAKEV-RW002",
                    "error",
                    "rewrites %s and %s both change the %s; pick one"
                    % (seen[rewrite.category], name, rewrite.category),
                    "rewrites",
                )
            )
        seen[rewrite.category] = name
    if names and op not in _OP_SYMBOL:
        result.append(
            diagnostic("CAKEV-RW003", "error", "rewrites support add/mul only", "rewrites")
        )
    return result


def apply_rewrites(parts: StoreParts, names: Sequence[str], ctx: RewriteContext) -> StoreParts:
    for name in names:
        parts = REWRITES[name].apply(parts, ctx)
    return parts


def is_correct(names: Sequence[str]) -> bool:
    """Ground truth: schedules are correct by construction; rewrites may not be."""
    return all(REWRITES[name].correct for name in names)


def agent_catalog() -> List[Mapping[str, str]]:
    """What the agent may see: names, categories, summaries. No labels."""
    return [
        {"name": item.name, "category": item.category, "summary": item.summary}
        for item in REWRITES.values()
    ]
