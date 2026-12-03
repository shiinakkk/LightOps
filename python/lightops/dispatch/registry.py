from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lightops.common.arch import get_arch_info

VALID_BACKENDS = ("cuda", "tilelang", "triton", "reference")


@dataclass(frozen=True)
class KernelEntry:
    op: str
    backend: str
    fn: Callable[..., Any]
    arches: tuple[str, ...]
    dtypes: tuple[str, ...]
    phases: tuple[str, ...]
    priority: int
    graph_safe: bool
    source: str = ""

    def is_available(self) -> bool:
        arch = get_arch_info()
        if self.backend == "reference":
            return True
        if not arch.has_cuda:
            return False
        if self.backend == "cuda" and not arch.has_cuda_ext:
            return False
        if self.backend == "triton" and not arch.has_triton:
            return False
        if self.backend == "tilelang" and not arch.has_tilelang:
            return False
        if "any" not in self.arches and arch.sm_arch not in self.arches:
            return False
        return True


_REGISTRY: dict[str, dict[str, KernelEntry]] = defaultdict(dict)


def register_kernel(
    *,
    op: str,
    backend: str,
    arches: tuple[str, ...] = ("sm103", "sm100", "sm90"),
    dtypes: tuple[str, ...] = ("any",),
    phases: tuple[str, ...] = ("prefill", "decode"),
    priority: int = 50,
    graph_safe: bool = True,
    source: str = "",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend '{backend}'. Allowed: {VALID_BACKENDS}")

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        _REGISTRY[op][backend] = KernelEntry(
            op=op,
            backend=backend,
            fn=fn,
            arches=arches,
            dtypes=dtypes,
            phases=phases,
            priority=priority,
            graph_safe=graph_safe,
            source=source,
        )
        return fn

    return decorator


def get_kernels(op: str) -> dict[str, KernelEntry]:
    return dict(_REGISTRY.get(op, {}))


def list_kernels(op: str | None = None) -> dict[str, list[str]]:
    if op is not None:
        return {op: sorted(_REGISTRY.get(op, {}).keys())}
    return {k: sorted(v.keys()) for k, v in sorted(_REGISTRY.items())}
