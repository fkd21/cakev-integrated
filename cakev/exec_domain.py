"""Dispatch source rendering for historical and filter-ablation repair domains.

The serialized ``exec_repair`` transport remains compatible. Each domain keeps
its own versioned identities, parameter validation and source implementation.
No outcomes, preferred edits or preflight labels are consulted here.
"""
from __future__ import annotations

from collections.abc import Mapping
from . import exec_repair as historical

ExecRepairParams = historical.ExecRepairParams


def _domain(task_id):
    if task_id in historical.TASKS:
        return historical
    from . import filter_repair
    if task_id in filter_repair.TASKS:
        return filter_repair
    raise ValueError("unknown source repair task %r" % task_id)


def normalize(value):
    if value is None:
        return None
    task_id = value.get("task_id") if isinstance(value, Mapping) else getattr(value, "task_id", None)
    return _domain(task_id).normalize(value)


def task_spec(task_id):
    return _domain(task_id).task_spec(task_id)


def identity_rewrites(rewrites, params):
    node = normalize(params)
    if node is None:
        return tuple(rewrites)
    if rewrites:
        raise ValueError("source repair cannot be combined with legacy rewrites")
    return (node.metadata_token,)


def render_store(params, op, inputs=("X", "Y"), output="Out", indent=""):
    node = normalize(params)
    if node is None:
        raise ValueError("source repair parameters are required")
    return _domain(node.task_id).render_store(node, op, inputs, output, indent)
