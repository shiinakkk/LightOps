"""Distributed communication operators (TP AllReduce & MoE EP Dispatch/Combine)."""

from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa

register_isa(OpISASpec(name="tp_allreduce", domain="comm", supported_dtypes=("bf16", "fp16", "fp32")))
register_isa(OpISASpec(name="ep_dispatch", domain="comm", supported_dtypes=("bf16", "fp8_e4m3")))
register_isa(OpISASpec(name="ep_combine", domain="comm", supported_dtypes=("bf16",)))

_DTYPE_TAG = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.float8_e4m3fn: "fp8_e4m3",
}


def tp_allreduce(
    tensor: torch.Tensor,
    *,
    peer_buffers: list[torch.Tensor] | None = None,
    group: object | None = None,
    symm_buf: torch.Tensor | None = None,
    symm_group_name: str | None = None,
    symm_hdl: object | None = None,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Low-latency TP AllReduce (native LightOps NVLink/NVLS multimem or NCCL fallback)."""
    return dispatch(
        "tp_allreduce",
        tensor,
        peer_buffers=peer_buffers,
        group=group,
        symm_buf=symm_buf,
        symm_group_name=symm_group_name,
        symm_hdl=symm_hdl,
        out=out,
        phase=phase,
        dtype=_DTYPE_TAG.get(tensor.dtype, "bf16"),
        num_tokens=tensor.shape[0] if tensor.ndim >= 1 else 1,
        backend=backend,
    )


def ep_dispatch(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    *,
    ep_size: int = 1,
    ep_rank: int = 0,
    group: object | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Dispatch tokens [M, H] to expert-grouped buffer + metadata for EP/MoE compute."""
    return dispatch(
        "ep_dispatch",
        x,
        topk_ids,
        topk_weights,
        num_experts,
        ep_size=ep_size,
        ep_rank=ep_rank,
        group=group,
        phase=phase,
        dtype=_DTYPE_TAG.get(x.dtype, "bf16"),
        num_tokens=x.shape[0],
        backend=backend,
    )


def ep_combine(
    expert_out: torch.Tensor,
    meta: dict,
    *,
    group: object | None = None,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Weighted unpermute & combine MoE expert outputs back to [M, H]."""
    return dispatch(
        "ep_combine",
        expert_out,
        meta,
        group=group,
        out=out,
        phase=phase,
        dtype=_DTYPE_TAG.get(expert_out.dtype, "bf16"),
        num_tokens=int(meta["num_tokens"]),
        backend=backend,
    )
