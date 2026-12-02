from __future__ import annotations

import functools
import importlib.util
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ArchInfo:
    has_cuda: bool
    sm_arch: str  # e.g. "sm100", "sm90", "cpu"
    device_name: str
    cuda_version: str | None
    has_triton: bool
    has_tilelang: bool
    has_cuda_ext: bool


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _has_cuda_ext() -> bool:
    try:
        import lightops._lightops_C  # noqa: F401
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def get_arch_info() -> ArchInfo:
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        major, minor = torch.cuda.get_device_capability()
        sm_arch = f"sm{major}{minor}"
        device_name = torch.cuda.get_device_name()
        cuda_version = torch.version.cuda
    else:
        sm_arch = "cpu"
        device_name = "cpu"
        cuda_version = None

    return ArchInfo(
        has_cuda=has_cuda,
        sm_arch=sm_arch,
        device_name=device_name,
        cuda_version=cuda_version,
        has_triton=_has_module("triton"),
        has_tilelang=_has_module("tilelang"),
        has_cuda_ext=_has_cuda_ext(),
    )
