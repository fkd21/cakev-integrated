"""CAKE-V extensions to cake-ir's CUDA lowering.

We reuse cake-ir's elementwise lowering unchanged and post-process its output:

1. **Static-shape specialization.** cake-ir always passes ``numel`` to the
   device kernel at run time. VOLTA needs array sizes and branch targets that
   are statically known, so for fixed-shape contracts the device kernel gets
   ``constexpr int64_t numel = N`` and the runtime argument is removed. The
   host launcher and its C ABI (``cake_launch_<name>(ptrs..., stream)``) are
   unchanged, so the same source is used for PTX export and for execution.
2. **Rewrites.** Optional named rewrites of the store statement (see
   ``cakev.rewrites``).

Every textual patch must match exactly once; otherwise lowering fails loudly
instead of producing a silently different kernel (e.g. after a cake-ir bump).
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Optional, Sequence

from cake_ir.backends.cuda import CudaCodegen, CudaModule, LoweringError
from cake_ir.ir import Kernel, Op

from .rewrites import RewriteContext, StoreParts, apply_rewrites
from .local_repair import LocalRepairParams, SHAPE, THREADS, VECTOR_WIDTH, normalize as normalize_local_repair, render_store
from .hard_repair import HardRepairParams, normalize as normalize_hard_repair, render_store as render_hard_store
from .diverse_repair import DiverseRepairParams, normalize as normalize_diverse_repair, render_store as render_diverse_store, task_spec
from .exec_domain import ExecRepairParams, normalize as normalize_exec_repair, render_store as render_exec_store, task_spec as exec_task_spec

_KERNEL_SIGNATURE = re.compile(r"(__global__ void \w+\([^)]*), int64_t numel\) \{\n")
_LAUNCH_CALL = re.compile(r">>>\(([^;]*), numel\);")
_STORE = re.compile(
    r"^(?P<indent>[ \t]*)if \(index < numel\) (?P<target>\w+\[index\]) = (?P<value>.*);$",
    re.MULTILINE,
)


def _sub_once(
    pattern: "re.Pattern[str]", replacement: Callable[["re.Match[str]"], str], text: str, what: str
) -> str:
    result, count = pattern.subn(replacement, text)
    if count != 1:
        raise LoweringError(
            "CAKEV-LOWER002: expected exactly one %s in cake-ir output, found %d" % (what, count)
        )
    return result


def elementwise_op(kernel: Kernel) -> Optional[Op]:
    ops = [op for op in kernel.body if op.opcode == "elementwise"]
    return ops[0] if len(ops) == 1 else None


class CakeVCodegen(CudaCodegen):
    def __init__(self, static_shape: bool = True, rewrites: Sequence[str] = (),
                 local_repair: Optional[LocalRepairParams | Mapping[str, Any]] = None,
                 hard_repair: Optional[HardRepairParams | Mapping[str, Any]] = None,
                 diverse_repair: Optional[DiverseRepairParams | Mapping[str, Any]] = None,
                 exec_repair: Optional[ExecRepairParams | Mapping[str, Any]] = None) -> None:
        self.static_shape = static_shape
        self.rewrites = tuple(rewrites)
        self.local_repair = normalize_local_repair(local_repair)
        self.hard_repair = normalize_hard_repair(hard_repair)
        self.diverse_repair = normalize_diverse_repair(diverse_repair)
        self.exec_repair = normalize_exec_repair(exec_repair)
        if sum(node is not None for node in (self.local_repair, self.hard_repair, self.diverse_repair, self.exec_repair)) > 1:
            raise ValueError("local_repair, hard_repair, diverse_repair and exec_repair are mutually exclusive")
        if self.local_repair is not None and (self.rewrites or not static_shape):
            raise ValueError("local repair requires static shape and no legacy rewrites")
        if self.hard_repair is not None and (self.rewrites or not static_shape):
            raise ValueError("hard repair requires static shape and no legacy rewrites")
        if self.diverse_repair is not None and (self.rewrites or not static_shape):
            raise ValueError("diverse repair requires static shape and no legacy rewrites")
        if self.exec_repair is not None and (self.rewrites or not static_shape):
            raise ValueError("executable repair requires static shape and no legacy rewrites")

    def lower(self, kernel: Kernel) -> CudaModule:
        module = super().lower(kernel)
        op = elementwise_op(kernel)
        if op is None:
            if self.rewrites or self.static_shape:
                raise LoweringError("CAKEV-LOWER003: CAKE-V lowering supports elementwise kernels")
            return module
        source = module.source
        if self.local_repair is not None:
            numel = kernel.resource_types()[op.outputs[0]].static_numel()
            if (numel != SHAPE or tuple(kernel.block_dim) != (THREADS, 1, 1)
                    or op.attributes["vector_width"] != VECTOR_WIDTH):
                raise LoweringError("CAKEV-LOCAL002: local repair requires N=127, threads=128, vector_width=1")
            metadata = kernel.to_dict().get("metadata", {}).get("cakev", {})
            if metadata.get("rewrites") != [self.local_repair.metadata_token]:
                raise LoweringError("CAKEV-LOCAL003: local parameters must be included in the kernel identity")
        if self.hard_repair is not None:
            numel = kernel.resource_types()[op.outputs[0]].static_numel()
            if (numel != SHAPE or tuple(kernel.block_dim) != (THREADS, 1, 1)
                    or op.attributes["vector_width"] != VECTOR_WIDTH):
                raise LoweringError("CAKEV-HARD002: hard repair requires N=127, threads=128, vector_width=1")
            metadata = kernel.to_dict().get("metadata", {}).get("cakev", {})
            if metadata.get("rewrites") != [self.hard_repair.metadata_token]:
                raise LoweringError("CAKEV-HARD003: hard parameters must be included in the kernel identity")
        if self.diverse_repair is not None:
            numel = kernel.resource_types()[op.outputs[0]].static_numel()
            if (numel != SHAPE or tuple(kernel.block_dim) != (THREADS, 1, 1)
                    or op.attributes["vector_width"] != VECTOR_WIDTH
                    or op.attributes["kind"] != task_spec(self.diverse_repair.task_id)["op"]):
                raise LoweringError("CAKEV-DIVERSE002: diverse repair requires its frozen operation, N=127, threads=128, vector_width=1")
            metadata = kernel.to_dict().get("metadata", {}).get("cakev", {})
            if metadata.get("rewrites") != [self.diverse_repair.metadata_token]:
                raise LoweringError("CAKEV-DIVERSE003: diverse parameters must be included in the kernel identity")
        if self.exec_repair is not None:
            numel = kernel.resource_types()[op.outputs[0]].static_numel()
            if (numel != SHAPE or tuple(kernel.block_dim) != (THREADS, 1, 1)
                    or op.attributes["vector_width"] != VECTOR_WIDTH
                    or op.attributes["kind"] != exec_task_spec(self.exec_repair.task_id)["op"]):
                raise LoweringError("CAKEV-EXEC002: executable repair requires its frozen operation, N=127, threads=128, vector_width=1")
            metadata = kernel.to_dict().get("metadata", {}).get("cakev", {})
            if metadata.get("rewrites") != [self.exec_repair.metadata_token]:
                raise LoweringError("CAKEV-EXEC003: exec parameters must be included in the kernel identity")
        if self.static_shape:
            numel = kernel.resource_types()[op.outputs[0]].static_numel()
            if numel is None:
                raise LoweringError(
                    "CAKEV-LOWER001: static-shape lowering requires static tensor shapes"
                )
            source = _sub_once(
                _KERNEL_SIGNATURE,
                lambda m: "%s) {\n  constexpr int64_t numel = %dLL;\n" % (m.group(1), numel),
                source,
                "device-kernel signature",
            )
            source = _sub_once(
                _LAUNCH_CALL, lambda m: ">>>(%s);" % m.group(1), source, "kernel launch"
            )
        if self.rewrites:
            context = RewriteContext(
                op=str(op.attributes["kind"]), inputs=tuple(op.inputs), output=op.outputs[0]
            )

            def rewrite_store(match: "re.Match[str]") -> str:
                parts = StoreParts(
                    guard="index < numel", target=match.group("target"), value=match.group("value")
                )
                return apply_rewrites(parts, self.rewrites, context).render(match.group("indent"))

            source = _sub_once(_STORE, rewrite_store, source, "elementwise store")
        elif self.local_repair is not None:
            source = _sub_once(
                _STORE,
                lambda match: render_store(self.local_repair, str(op.attributes["kind"]),
                                           tuple(op.inputs), op.outputs[0], match.group("indent")),
                source,
                "elementwise store",
            )
        elif self.hard_repair is not None:
            source = _sub_once(
                _STORE,
                lambda match: render_hard_store(self.hard_repair, str(op.attributes["kind"]),
                                                tuple(op.inputs), op.outputs[0], match.group("indent")),
                source,
                "elementwise store",
            )
        elif self.diverse_repair is not None:
            source = _sub_once(
                _STORE,
                lambda match: render_diverse_store(self.diverse_repair, str(op.attributes["kind"]),
                                                   tuple(op.inputs), op.outputs[0], match.group("indent")),
                source,
                "elementwise store",
            )
        elif self.exec_repair is not None:
            source = _sub_once(
                _STORE,
                lambda match: render_exec_store(self.exec_repair, str(op.attributes["kind"]),
                                                tuple(op.inputs), op.outputs[0], match.group("indent")),
                source,
                "elementwise store",
            )
        banner = "// CAKE-V: static_shape=%s rewrites=%s\n" % (
            self.static_shape,
            ",".join(self.rewrites) or "none",
        )
        if self.local_repair is not None:
            banner += "// CAKE-V local repair: %s %s\n" % (self.local_repair.name, self.local_repair.metadata_token)
        if self.hard_repair is not None:
            banner += "// CAKE-V hard repair: %s %s\n" % (self.hard_repair.name, self.hard_repair.metadata_token)
        if self.diverse_repair is not None:
            banner += "// CAKE-V diverse repair: %s %s\n" % (self.diverse_repair.name, self.diverse_repair.metadata_token)
        if self.exec_repair is not None:
            banner += "// CAKE-V executable repair: %s %s\n" % (self.exec_repair.name, self.exec_repair.metadata_token)
        first_newline = source.index("\n") + 1
        source = source[:first_newline] + banner + source[first_newline:]
        return CudaModule(source, module.kernel_symbol, module.launch_symbol)
