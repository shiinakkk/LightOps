from __future__ import annotations

import os
from lightops.common.compile_cache import get_cache_dir


def configure_triton_cache() -> None:
    if "TRITON_CACHE_DIR" not in os.environ:
        os.environ["TRITON_CACHE_DIR"] = str(get_cache_dir("triton"))


def is_triton_available() -> bool:
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False
