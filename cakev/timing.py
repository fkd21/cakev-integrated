"""GPU latency measurement with CUDA events and cold-L2 samples."""

from __future__ import annotations

import platform
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class TimingReport:
    median_us: float
    mean_us: float
    min_us: float
    max_us: float
    p10_us: float
    p90_us: float
    iterations: int
    warmup: int
    flush_l2: bool
    effective_gbps: Optional[float]
    device: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _percentile(sorted_values: List[float], fraction: float) -> float:
    index = min(len(sorted_values) - 1, max(0, round(fraction * (len(sorted_values) - 1))))
    return sorted_values[index]


def device_info() -> Dict[str, Any]:
    import torch

    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        info.update(
            {
                "name": props.name,
                "capability": "%d.%d" % (props.major, props.minor),
                "multiprocessors": props.multi_processor_count,
                "memory_gb": round(props.total_memory / 2**30, 2),
                "l2_bytes": getattr(props, "L2_cache_size", None),
            }
        )
    return info


def benchmark(
    launch: Callable[[], None],
    *,
    warmup: int = 20,
    iterations: int = 200,
    flush_l2: bool = True,
    bytes_moved: Optional[int] = None,
) -> TimingReport:
    """Time ``launch`` (which must enqueue on the current stream) in microseconds."""
    import torch

    stream = torch.cuda.current_stream()
    flush_buffer = None
    if flush_l2:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        l2_bytes = int(getattr(props, "L2_cache_size", 0) or (64 << 20))
        flush_buffer = torch.empty(max(2 * l2_bytes, 1 << 20) // 4, device="cuda")

    for _ in range(warmup):
        launch()
    torch.cuda.synchronize()

    samples: List[float] = []
    for _ in range(iterations):
        if flush_buffer is not None:
            flush_buffer.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        launch()
        end.record(stream)
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)

    ordered = sorted(samples)
    median = statistics.median(ordered)
    return TimingReport(
        median_us=median,
        mean_us=statistics.fmean(ordered),
        min_us=ordered[0],
        max_us=ordered[-1],
        p10_us=_percentile(ordered, 0.10),
        p90_us=_percentile(ordered, 0.90),
        iterations=iterations,
        warmup=warmup,
        flush_l2=flush_l2,
        effective_gbps=(bytes_moved / (median * 1e-6) / 1e9) if bytes_moved else None,
        device=device_info(),
    )
