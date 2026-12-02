from __future__ import annotations

import os
from dataclasses import dataclass

import torch

_DEBUG_CONTRACTS = os.environ.get("LIGHTOPS_DEBUG_CONTRACT", "0") == "1"


@dataclass(frozen=True)
class TensorSpec:
    name: str
    ndim: int | None = None
    dtypes: tuple[torch.dtype, ...] | None = None
    contiguous: bool = True
    last_dim_multiple: int | None = None


def validate_tensor(tensor: torch.Tensor, spec: TensorSpec, *, force: bool = False) -> None:
    if not force and not _DEBUG_CONTRACTS:
        return
    if spec.ndim is not None and tensor.ndim != spec.ndim:
        raise ValueError(f"{spec.name}: expected ndim={spec.ndim}, got {tensor.ndim}")
    if spec.dtypes is not None and tensor.dtype not in spec.dtypes:
        raise ValueError(f"{spec.name}: expected dtype in {spec.dtypes}, got {tensor.dtype}")
    if spec.contiguous and not tensor.is_contiguous():
        raise ValueError(f"{spec.name}: tensor must be contiguous")
    if spec.last_dim_multiple is not None and tensor.shape[-1] % spec.last_dim_multiple != 0:
        raise ValueError(
            f"{spec.name}: last dim {tensor.shape[-1]} not divisible by {spec.last_dim_multiple}"
        )
