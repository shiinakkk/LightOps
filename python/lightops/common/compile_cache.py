from __future__ import annotations

import hashlib
import os
from pathlib import Path


def get_cache_dir(subdir: str = "") -> Path:
    root = Path(os.environ.get("LIGHTOPS_CACHE_DIR", Path.home() / ".cache" / "lightops"))
    target = root / subdir if subdir else root
    target.mkdir(parents=True, exist_ok=True)
    return target


def make_cache_key(*parts: object) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()[:24]
