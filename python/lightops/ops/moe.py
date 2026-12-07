"""MoE routing, permutation, and unpermutation interfaces (288 routed + 1 shared, top-8)."""

from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(name="moe_topk_route", domain="moe", supported_dtypes=("fp32", "bf16"))
)
register_isa(
    OpISASpec(name="moe_permute", domain="moe", supported_dtypes=("bf16", "fp8_e4m3"))
)
register_isa(
    OpISASpec(name="moe_unpermute", domain="moe", supported_dtypes=("bf16",))
)
register_isa(
    OpISASpec(name="moe_masked_scatter_fp8", domain="moe", supported_dtypes=("fp8_e4m3",))
)
register_isa(
    OpISASpec(name="moe_masked_combine", domain="moe", supported_dtypes=("bf16",))
)
register_isa(
    OpISASpec(name="moe_contiguous_permute_fp8", domain="moe", supported_dtypes=("fp8_e4m3",), phases=("prefill",))
)
register_isa(
    OpISASpec(name="moe_contiguous_unpermute", domain="moe", supported_dtypes=("bf16",), phases=("prefill",))
)
register_isa(
    OpISASpec(
        name="mega_fp8_moe_ep",
        domain="moe",
        supported_dtypes=("fp8_e4m3",),
        phases=("decode", "verify"),
        fuses_from=(
            "ep_dispatch",
            "fp8_grouped_gemm_masked",
            "silu_and_mul_fp8_quant",
            "fp8_grouped_gemm_masked",
            "ep_combine",
        ),
    )
)


def moe_topk_route(
    router_logits: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    topk: int = 8,
    routed_scaling_factor: float = 2.5,
    renormalize: bool = True,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GLM-5.3-Flash sigmoid + noaux_tc bias MoE Top-K router."""
    dtype_tag = "fp32" if router_logits.dtype == torch.float32 else "bf16"
    return dispatch(
        "moe_topk_route",
        router_logits,
        bias=bias,
        topk=topk,
        routed_scaling_factor=routed_scaling_factor,
        renormalize=renormalize,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        phase=phase,
        dtype=dtype_tag,
        num_tokens=router_logits.shape[0],
        backend=backend,
    )


def moe_masked_scatter_fp8(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    m_max: int,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    masked_m: torch.Tensor | None = None,
    slot_pos: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-memset-free FP8 scatter into [G, M_max, H] expert buffer (CUDA Graph safe)."""
    return dispatch(
        "moe_masked_scatter_fp8",
        x_fp8,
        x_scale,
        topk_ids,
        num_experts,
        m_max,
        out_fp8=out_fp8,
        out_scale=out_scale,
        masked_m=masked_m,
        slot_pos=slot_pos,
        phase=phase,
        dtype="fp8_e4m3",
        num_tokens=x_fp8.shape[0],
        backend=backend,
    )


def moe_masked_combine(
    w2_out: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_pos: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Fused weighted gather from [G, M_max, H] + optional shared expert residual add."""
    return dispatch(
        "moe_masked_combine",
        w2_out,
        topk_ids,
        topk_weights,
        slot_pos,
        shared_out=shared_out,
        out=out,
        phase=phase,
        dtype="bf16",
        num_tokens=topk_ids.shape[0],
        backend=backend,
    )


register_isa(
    OpISASpec(
        name="moe_fp8_w2_combine",
        domain="moe",
        supported_dtypes=("fp8_e4m3",),
        fuses_from=("fp8_grouped_gemm_masked", "moe_masked_combine"),
    )
)


def moe_fp8_w2_combine(
    a_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    b_fp8: torch.Tensor,
    b_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_pos: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Output-stationary fused MoE W2 FP8 GEMM + weighted combine + optional shared residual add."""
    return dispatch(
        "moe_fp8_w2_combine",
        a_fp8,
        a_scale,
        b_fp8,
        b_scale,
        topk_ids,
        topk_weights,
        slot_pos,
        shared_out=shared_out,
        out=out,
        phase=phase,
        dtype="fp8_e4m3",
        num_tokens=topk_ids.shape[0],
        backend=backend,
    )


def moe_contiguous_permute_fp8(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    *,
    block_size: int = 128,
    phase: str = "prefill",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Permute FP8 tokens into 128-aligned contiguous expert groups for prefill grouped GEMM."""
    return dispatch(
        "moe_contiguous_permute_fp8",
        x_fp8,
        x_scale,
        topk_ids,
        num_experts,
        block_size=block_size,
        phase=phase,
        dtype="fp8_e4m3",
        num_tokens=x_fp8.shape[0],
        backend=backend,
    )


def moe_contiguous_unpermute(
    w2_out: torch.Tensor,
    scatter_map: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    phase: str = "prefill",
    backend: str | None = None,
) -> torch.Tensor:
    """Weighted unpermute from 128-aligned contiguous MoE output + optional shared residual."""
    return dispatch(
        "moe_contiguous_unpermute",
        w2_out,
        scatter_map,
        topk_weights,
        shared_out=shared_out,
        out=out,
        phase=phase,
        dtype="bf16",
        num_tokens=topk_weights.shape[0],
        backend=backend,
    )
