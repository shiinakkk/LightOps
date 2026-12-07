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
    hot_reloaded: bool = False

    def is_available(self) -> bool:
        arch = get_arch_info()
        if self.backend == "reference":
            return True
        if not arch.has_cuda:
            return False
        if self.backend == "cuda" and not self.hot_reloaded and not arch.has_cuda_ext:
            return False
        if self.backend == "triton" and not arch.has_triton:
            return False
        if self.backend == "tilelang" and not arch.has_tilelang:
            return False
        if "any" not in self.arches and arch.sm_arch not in self.arches:
            return False
        return True


_REGISTRY: dict[str, dict[str, KernelEntry]] = defaultdict(dict)
_HOT_OVERRIDES: dict[str, KernelEntry] = {}
_STAGED_REGISTRATIONS: list[KernelEntry] | None = None


def begin_registration_staging() -> list[KernelEntry]:
    """Capture subsequent @register_kernel calls without mutating _REGISTRY."""
    global _STAGED_REGISTRATIONS
    staged: list[KernelEntry] = []
    _STAGED_REGISTRATIONS = staged
    return staged


def end_registration_staging() -> list[KernelEntry]:
    """Stop capturing @register_kernel calls and return captured entries."""
    global _STAGED_REGISTRATIONS
    staged = _STAGED_REGISTRATIONS or []
    _STAGED_REGISTRATIONS = None
    return staged


def set_kernel_entry(entry: KernelEntry) -> KernelEntry | None:
    """Directly install a KernelEntry into _REGISTRY, returning the previous entry if any."""
    prev = _REGISTRY.get(entry.op, {}).get(entry.backend)
    _REGISTRY[entry.op][entry.backend] = entry
    return prev


def remove_kernel_entry(op: str, backend: str) -> KernelEntry | None:
    """Remove a KernelEntry from _REGISTRY if present."""
    entries = _REGISTRY.get(op)
    if not entries or backend not in entries:
        return None
    removed = entries.pop(backend)
    if not entries:
        _REGISTRY.pop(op, None)
    return removed


def set_hot_override(op: str, entry: KernelEntry | None) -> None:
    """Pin (or clear) a hot-reloaded kernel override for `op`."""
    if entry is None:
        _HOT_OVERRIDES.pop(op, None)
    else:
        _HOT_OVERRIDES[op] = entry


def get_hot_override(op: str) -> KernelEntry | None:
    return _HOT_OVERRIDES.get(op)


def list_hot_overrides() -> dict[str, KernelEntry]:
    return dict(_HOT_OVERRIDES)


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
        entry = KernelEntry(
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
        if _STAGED_REGISTRATIONS is not None:
            _STAGED_REGISTRATIONS.append(entry)
        else:
            _REGISTRY[op][backend] = entry
        return fn

    return decorator


def get_kernels(op: str) -> dict[str, KernelEntry]:
    return dict(_REGISTRY.get(op, {}))


def list_kernels(op: str | None = None) -> dict[str, list[str]]:
    if op is not None:
        return {op: sorted(_REGISTRY.get(op, {}).keys())}
    return {k: sorted(v.keys()) for k, v in sorted(_REGISTRY.items())}
