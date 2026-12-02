from __future__ import annotations

from collections.abc import Callable
from typing import Any

from lightops.common.arch import get_arch_info
from lightops.common.compile_cache import get_cache_dir, make_cache_key

_COMPILED_CACHE: dict[str, Any] = {}


def is_tilelang_available() -> bool:
    try:
        import tilelang  # noqa: F401
        return True
    except Exception:
        return False


def get_or_compile_tilelang(
    op_name: str,
    spec_key: tuple[object, ...],
    builder_fn: Callable[[], Any],
) -> Any:
    """In-memory + disk-keyed cache wrapper for TileLang kernels so hot paths never re-JIT."""
    arch = get_arch_info().sm_arch
    cache_key = make_cache_key("tilelang", op_name, arch, *spec_key)
    if cache_key in _COMPILED_CACHE:
        return _COMPILED_CACHE[cache_key]

    _ = get_cache_dir("tilelang")
    compiled = builder_fn()
    _COMPILED_CACHE[cache_key] = compiled
    return compiled
