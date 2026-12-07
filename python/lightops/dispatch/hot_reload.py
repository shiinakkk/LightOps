"""Online kernel hot-reload for LightOps (Python / Triton / TileLang / standalone .cu).

Allows swapping operator implementations in-process without restarting the engine or
reloading model weights. Works seamlessly with LightInfer's CUDA Graph invalidation and
re-capture lifecycle.

Key guarantees:
- Atomic staging: syntax errors or runtime import failures inside a kernel file never
  partially mutate the dispatch registry.
- Exact restore: original KernelEntry objects are preserved on first override so
  `restore_kernel` / `restore_all_kernels` / `restore_kernel_registry` revert cleanly.
- Versioned extension loading: standalone `.cu` files are incrementally compiled under a
  monotonically increasing module name (`_lightops_hot_<op>_v<gen>`) so Linux `dlopen`
  loads each new version cleanly without colliding with `_lightops_C.so`.
"""

from __future__ import annotations

import functools
import linecache
import re
import sys
import tempfile
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from lightops.common.arch import get_arch_info
from lightops.dispatch.registry import (
    VALID_BACKENDS,
    KernelEntry,
    _HOT_OVERRIDES,
    _REGISTRY,
    begin_registration_staging,
    end_registration_staging,
    get_kernels,
    remove_kernel_entry,
    set_hot_override,
    set_kernel_entry,
)
from lightops.dispatch.router import resolve_backend

_HOT_GEN: int = 0
# Maps (op, backend) -> original KernelEntry (or None if the slot did not exist before hot-reload)
_ORIGINAL_ENTRIES: dict[tuple[str, str], KernelEntry | None] = {}
# Maps (op, backend) -> currently active KernelReloadRecord
_ACTIVE_RECORDS: dict[tuple[str, str], KernelReloadRecord] = {}


@dataclass(frozen=True)
class KernelReloadRecord:
    op: str
    backend: str
    generation: int
    module_name: str
    source_path: str
    force_select: bool
    replaced_previous: bool
    entry: KernelEntry


@dataclass(frozen=True)
class KernelRegistrySnapshot:
    registry: dict[str, dict[str, KernelEntry]]
    hot_overrides: dict[str, KernelEntry]
    original_entries: dict[tuple[str, str], KernelEntry | None]
    active_records: dict[tuple[str, str], KernelReloadRecord]


def snapshot_kernel_registry() -> KernelRegistrySnapshot:
    """Capture a complete snapshot of LightOps dispatch registry & hot-reload state."""
    return KernelRegistrySnapshot(
        registry={op: dict(backends) for op, backends in _REGISTRY.items()},
        hot_overrides=dict(_HOT_OVERRIDES),
        original_entries=dict(_ORIGINAL_ENTRIES),
        active_records=dict(_ACTIVE_RECORDS),
    )


def restore_kernel_registry(snap: KernelRegistrySnapshot) -> None:
    """Restore LightOps dispatch registry & hot-reload state from a snapshot."""
    _REGISTRY.clear()
    for op, backends in snap.registry.items():
        _REGISTRY[op] = dict(backends)
    _HOT_OVERRIDES.clear()
    _HOT_OVERRIDES.update(snap.hot_overrides)
    _ORIGINAL_ENTRIES.clear()
    _ORIGINAL_ENTRIES.update(snap.original_entries)
    _ACTIVE_RECORDS.clear()
    _ACTIVE_RECORDS.update(snap.active_records)


def _next_gen() -> int:
    global _HOT_GEN
    _HOT_GEN += 1
    return _HOT_GEN


def _sanitize_ident(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


def _default_backend_for_op(op: str) -> str:
    """Infer the most sensible backend to override when caller omits `backend`."""
    try:
        return resolve_backend(op).backend
    except Exception:
        arch = get_arch_info()
        return "cuda" if arch.has_cuda else "reference"


def _inherit_metadata(
    op: str,
    backend: str,
    *,
    arches: tuple[str, ...] | None,
    dtypes: tuple[str, ...] | None,
    phases: tuple[str, ...] | None,
    priority: int | None,
    graph_safe: bool | None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], int, bool]:
    existing = get_kernels(op).get(backend)
    if existing is not None:
        return (
            arches if arches is not None else existing.arches,
            dtypes if dtypes is not None else existing.dtypes,
            phases if phases is not None else existing.phases,
            priority if priority is not None else max(existing.priority, 95),
            graph_safe if graph_safe is not None else existing.graph_safe,
        )
    return (
        arches if arches is not None else ("any",),
        dtypes if dtypes is not None else ("any",),
        phases if phases is not None else ("prefill", "decode", "verify"),
        priority if priority is not None else 95,
        graph_safe if graph_safe is not None else True,
    )


def _commit_entries(
    entries: Sequence[KernelEntry],
    *,
    generation: int,
    module_name: str,
    source_path: str,
    force_select: bool,
) -> list[KernelReloadRecord]:
    records: list[KernelReloadRecord] = []
    for raw_entry in entries:
        entry = replace(raw_entry, hot_reloaded=True)
        key = (entry.op, entry.backend)
        prev = _REGISTRY.get(entry.op, {}).get(entry.backend)
        if key not in _ORIGINAL_ENTRIES:
            _ORIGINAL_ENTRIES[key] = prev
        set_kernel_entry(entry)
        if force_select:
            set_hot_override(entry.op, entry)
        rec = KernelReloadRecord(
            op=entry.op,
            backend=entry.backend,
            generation=generation,
            module_name=module_name,
            source_path=source_path,
            force_select=force_select,
            replaced_previous=(prev is not None),
            entry=entry,
        )
        _ACTIVE_RECORDS[key] = rec
        records.append(rec)
    return records


def reload_kernel_fn(
    op: str,
    fn: Callable[..., Any],
    *,
    backend: str | None = None,
    arches: tuple[str, ...] | None = None,
    dtypes: tuple[str, ...] | None = None,
    phases: tuple[str, ...] | None = None,
    priority: int | None = None,
    graph_safe: bool | None = None,
    source: str = "<in-memory>",
    force_select: bool = True,
) -> KernelReloadRecord:
    """Hot-reload an operator directly from an in-memory Python callable."""
    if not callable(fn):
        raise TypeError(f"Kernel implementation for '{op}' must be callable, got {type(fn).__name__}")
    resolved_backend = backend or _default_backend_for_op(op)
    if resolved_backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend '{resolved_backend}'. Allowed: {VALID_BACKENDS}")

    eff_arches, eff_dtypes, eff_phases, eff_prio, eff_gs = _inherit_metadata(
        op,
        resolved_backend,
        arches=arches,
        dtypes=dtypes,
        phases=phases,
        priority=priority,
        graph_safe=graph_safe,
    )
    gen = _next_gen()
    entry = KernelEntry(
        op=op,
        backend=resolved_backend,
        fn=fn,
        arches=eff_arches,
        dtypes=eff_dtypes,
        phases=eff_phases,
        priority=eff_prio,
        graph_safe=eff_gs,
        source=source,
        hot_reloaded=True,
    )
    return _commit_entries(
        [entry],
        generation=gen,
        module_name=getattr(fn, "__module__", "<in-memory>"),
        source_path=source,
        force_select=force_select,
    )[0]


def reload_kernel_from_file(
    path: str | Path,
    *,
    op: str | None = None,
    backend: str | None = None,
    fn_name: str | None = None,
    arches: tuple[str, ...] | None = None,
    dtypes: tuple[str, ...] | None = None,
    phases: tuple[str, ...] | None = None,
    priority: int | None = None,
    graph_safe: bool | None = None,
    force_select: bool = True,
) -> list[KernelReloadRecord]:
    """Atomically hot-reload one or more kernels from a Python file (PyTorch / Triton / TileLang).

    Supports two authoring styles:
    1. Decorator style: the file uses `@register_kernel(op=..., backend=...)`. All decorated
       kernels in the file are staged during import and committed atomically on success.
       Optional `op` / `backend` arguments act as filters/assertions.
    2. Plain function style: the file defines a regular function (no decorator). Requires `op`;
       the target function is located via `fn_name`, `<op>_<backend>`, `<op>`, or `kernel`.
    """
    file_path = Path(path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Kernel file not found: {file_path}")

    gen = _next_gen()
    unique_name = f"lightops._hot.{_sanitize_ident(file_path.stem)}_v{gen}"

    # Read & compile source directly (bypassing .pyc mtime/size caches) and refresh linecache
    # so Triton/TileLang/@jit `inspect.getsource` always sees the latest file contents.
    source_text = file_path.read_text(encoding="utf-8")
    linecache.checkcache(str(file_path))
    code_obj = compile(source_text, str(file_path), "exec")

    mod = types.ModuleType(unique_name)
    mod.__file__ = str(file_path)
    mod.__package__ = ""
    begin_registration_staging()
    try:
        sys.modules[unique_name] = mod
        exec(code_obj, mod.__dict__)
        staged = end_registration_staging()
    except Exception:
        end_registration_staging()
        sys.modules.pop(unique_name, None)
        raise

    # Style 1: File used @register_kernel(...)
    if staged:
        selected = staged
        if op is not None:
            selected = [e for e in selected if e.op == op]
        if backend is not None:
            selected = [e for e in selected if e.backend == backend]
        if not selected:
            sys.modules.pop(unique_name, None)
            raise ValueError(
                f"Kernel file '{file_path}' registered {[(e.op, e.backend) for e in staged]}, "
                f"none matched filter (op={op!r}, backend={backend!r})"
            )
        patched: list[KernelEntry] = []
        for e in selected:
            patched.append(
                replace(
                    e,
                    arches=arches if arches is not None else e.arches,
                    dtypes=dtypes if dtypes is not None else e.dtypes,
                    phases=phases if phases is not None else e.phases,
                    priority=priority if priority is not None else e.priority,
                    graph_safe=graph_safe if graph_safe is not None else e.graph_safe,
                    source=e.source or str(file_path),
                    hot_reloaded=True,
                )
            )
        return _commit_entries(
            patched,
            generation=gen,
            module_name=unique_name,
            source_path=str(file_path),
            force_select=force_select,
        )

    # Style 2: Plain function file (no @register_kernel decorator)
    if op is None:
        sys.modules.pop(unique_name, None)
        raise ValueError(
            f"Kernel file '{file_path}' did not call @register_kernel; pass `op=...` "
            "(and optionally `fn_name=...`) to bind a plain function."
        )

    resolved_backend = backend or _default_backend_for_op(op)
    if resolved_backend not in VALID_BACKENDS:
        sys.modules.pop(unique_name, None)
        raise ValueError(f"Unsupported backend '{resolved_backend}'. Allowed: {VALID_BACKENDS}")

    candidate_names = (
        [fn_name]
        if fn_name is not None
        else [f"{op}_{resolved_backend}", op, "kernel"]
    )
    fn = None
    for cand in candidate_names:
        obj = getattr(mod, cand, None)
        if callable(obj):
            fn = obj
            break
    if fn is None:
        sys.modules.pop(unique_name, None)
        raise AttributeError(
            f"Kernel file '{file_path}' does not define any callable among {candidate_names}"
        )

    eff_arches, eff_dtypes, eff_phases, eff_prio, eff_gs = _inherit_metadata(
        op,
        resolved_backend,
        arches=arches,
        dtypes=dtypes,
        phases=phases,
        priority=priority,
        graph_safe=graph_safe,
    )
    entry = KernelEntry(
        op=op,
        backend=resolved_backend,
        fn=fn,
        arches=eff_arches,
        dtypes=eff_dtypes,
        phases=eff_phases,
        priority=eff_prio,
        graph_safe=eff_gs,
        source=str(file_path),
        hot_reloaded=True,
    )
    return _commit_entries(
        [entry],
        generation=gen,
        module_name=unique_name,
        source_path=str(file_path),
        force_select=force_select,
    )


def reload_kernel_from_cu(
    cu_paths: str | Path | Sequence[str | Path],
    *,
    op: str,
    fn_name: str | None = None,
    wrapper: Callable[..., Any] | None = None,
    backend: str = "cuda",
    extra_cuda_cflags: Sequence[str] | None = None,
    extra_cflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str | Path] | None = None,
    build_dir: str | Path | None = None,
    rank: int | None = None,
    arches: tuple[str, ...] | None = None,
    dtypes: tuple[str, ...] | None = None,
    phases: tuple[str, ...] | None = None,
    priority: int | None = None,
    graph_safe: bool | None = None,
    force_select: bool = True,
    verbose: bool = False,
) -> KernelReloadRecord:
    """Incrementally compile & hot-reload a standalone .cu/.cpp kernel as a versioned .so.

    The source file should expose its entry point via:
        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("<fn_name>", &...); }

    Each invocation builds a distinct extension name (`_lightops_hot_<op>_v<gen>`) in an
    isolated build directory, avoiding Linux `dlopen` / `TORCH_LIBRARY` name collisions with
    `_lightops_C.so` and avoiding multi-rank nvcc build races when `rank` is supplied.
    """
    from torch.utils.cpp_extension import load as load_cpp_ext

    raw_paths = [cu_paths] if isinstance(cu_paths, (str, Path)) else list(cu_paths)
    sources = [str(Path(p).resolve()) for p in raw_paths]
    for src in sources:
        if not Path(src).exists():
            raise FileNotFoundError(f"CUDA/C++ kernel source not found: {src}")

    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend '{backend}'. Allowed: {VALID_BACKENDS}")

    gen = _next_gen()
    ext_name = f"_lightops_hot_{_sanitize_ident(op)}_v{gen}"

    if build_dir is not None:
        base_build = Path(build_dir)
    else:
        base_build = Path(tempfile.gettempdir()) / "lightops_hot_build"
    if rank is not None:
        base_build = base_build / f"rank{rank}"
    target_build = base_build / ext_name
    target_build.mkdir(parents=True, exist_ok=True)

    ext_mod = load_cpp_ext(
        name=ext_name,
        sources=sources,
        extra_cflags=list(extra_cflags) if extra_cflags else ["-O3"],
        extra_cuda_cflags=list(extra_cuda_cflags) if extra_cuda_cflags else ["-O3"],
        extra_include_paths=[str(Path(p).resolve()) for p in extra_include_paths]
        if extra_include_paths
        else None,
        build_directory=str(target_build),
        verbose=verbose,
    )

    if wrapper is not None:
        if not callable(wrapper):
            raise TypeError(f"`wrapper` must be callable, got {type(wrapper).__name__}")
        kernel_fn: Callable[..., Any] = functools.partial(wrapper, ext_mod)
    else:
        symbol = fn_name or op
        kernel_fn = getattr(ext_mod, symbol, None)
        if not callable(kernel_fn):
            raise AttributeError(
                f"Compiled extension '{ext_name}' from {sources} does not export callable '{symbol}'"
            )

    eff_arches, eff_dtypes, eff_phases, eff_prio, eff_gs = _inherit_metadata(
        op,
        backend,
        arches=arches,
        dtypes=dtypes,
        phases=phases,
        priority=priority,
        graph_safe=graph_safe,
    )
    entry = KernelEntry(
        op=op,
        backend=backend,
        fn=kernel_fn,
        arches=eff_arches,
        dtypes=eff_dtypes,
        phases=eff_phases,
        priority=eff_prio,
        graph_safe=eff_gs,
        source=", ".join(sources),
        hot_reloaded=True,
    )
    return _commit_entries(
        [entry],
        generation=gen,
        module_name=ext_name,
        source_path=", ".join(sources),
        force_select=force_select,
    )[0]


def restore_kernel(op: str, backend: str | None = None) -> list[tuple[str, str]]:
    """Restore hot-reloaded kernel(s) for `op` (and optional `backend`) back to original state."""
    restored: list[tuple[str, str]] = []
    keys = [
        k
        for k in list(_ACTIVE_RECORDS.keys())
        if k[0] == op and (backend is None or k[1] == backend)
    ]
    for key in keys:
        k_op, k_backend = key
        orig = _ORIGINAL_ENTRIES.pop(key, None)
        if orig is None:
            remove_kernel_entry(k_op, k_backend)
        else:
            set_kernel_entry(orig)
        _ACTIVE_RECORDS.pop(key, None)
        restored.append(key)

    # Clear hot override if it belonged to a restored backend (or if all backends for `op` restored)
    current_override = _HOT_OVERRIDES.get(op)
    if current_override is not None:
        if backend is None or current_override.backend == backend:
            set_hot_override(op, None)
    return restored


def restore_all_kernels() -> list[tuple[str, str]]:
    """Restore every currently hot-reloaded kernel back to its pristine baseline."""
    restored: list[tuple[str, str]] = []
    for op in sorted({k[0] for k in _ACTIVE_RECORDS.keys()}):
        restored.extend(restore_kernel(op))
    _HOT_OVERRIDES.clear()
    return restored


def list_hot_kernels() -> dict[tuple[str, str], KernelReloadRecord]:
    """Return a copy of all active hot-reloaded kernel records."""
    return dict(_ACTIVE_RECORDS)
