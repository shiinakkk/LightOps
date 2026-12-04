from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="moe_topk_route",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("fp32", "bf16"),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA MoE Top-K router (csrc/kernels/moe/moe_topk_route.cu)",
)
def moe_topk_route_cuda(
    router_logits: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    topk: int = 8,
    routed_scaling_factor: float = 2.5,
    renormalize: bool = True,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import lightops._lightops_C  # noqa: F401

    m = router_logits.shape[0]
    dev = router_logits.device
    if topk_weights is None:
        topk_weights = torch.empty((m, topk), dtype=torch.float32, device=dev)
    if topk_ids is None:
        topk_ids = torch.empty((m, topk), dtype=torch.int32, device=dev)
    torch.ops._lightops_C.moe_topk_route(
        router_logits, bias, topk_weights, topk_ids, int(topk), float(routed_scaling_factor), bool(renormalize)
    )
    return topk_weights, topk_ids


@register_kernel(
    op="moe_masked_scatter_fp8",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("fp8_e4m3",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA zero-memset-free MoE masked FP8 scatter (csrc/kernels/moe/moe_masked_ops.cu)",
)
def moe_masked_scatter_fp8_cuda(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import lightops._lightops_C  # noqa: F401

    m, h = x_fp8.shape
    k_top = topk_ids.shape[1]
    dev = x_fp8.device
    o_fp8 = out_fp8 if out_fp8 is not None else torch.empty((num_experts, m_max, h), dtype=torch.float8_e4m3fn, device=dev)
    o_sc = out_scale if out_scale is not None else torch.empty((num_experts, m_max, x_scale.shape[1]), dtype=torch.float32, device=dev)
    mm = masked_m if masked_m is not None else torch.empty((num_experts,), dtype=torch.int32, device=dev)
    sp = slot_pos if slot_pos is not None else torch.empty((m, k_top), dtype=torch.int32, device=dev)
    torch.ops._lightops_C.moe_masked_scatter_fp8(
        x_fp8.contiguous(), x_scale.contiguous(), topk_ids.to(torch.int32).contiguous(),
        o_fp8, o_sc, mm, sp
    )
    return o_fp8, o_sc, mm, sp


@register_kernel(
    op="moe_masked_combine",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA fused MoE masked combine + shared residual (csrc/kernels/moe/moe_masked_ops.cu)",
)
def moe_masked_combine_cuda(
    w2_out: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_pos: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    m = topk_ids.shape[0]
    h = w2_out.shape[-1]
    res = out if out is not None else torch.empty((m, h), dtype=w2_out.dtype, device=w2_out.device)
    torch.ops._lightops_C.moe_masked_combine(
        w2_out.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.float().contiguous(),
        slot_pos.to(torch.int32).contiguous(),
        shared_out.contiguous() if shared_out is not None else None,
        res,
    )
    return res


@register_kernel(
    op="moe_fp8_w2_combine",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("fp8_e4m3",),
    phases=("decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA output-stationary MoE W2 FP8 GEMM + combine + shared add (fp8_block_gemm_sm100.cu)",
)
def moe_fp8_w2_combine_cuda(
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
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    m = topk_ids.shape[0]
    n = b_fp8.shape[1]
    res = out if out is not None else torch.empty((m, n), dtype=torch.bfloat16, device=a_fp8.device)
    torch.ops._lightops_C.moe_fp8_w2_combine_decode(
        a_fp8.contiguous(),
        a_scale.contiguous(),
        b_fp8.contiguous(),
        b_scale.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.float().contiguous(),
        slot_pos.to(torch.int32).contiguous(),
        shared_out.contiguous() if shared_out is not None else None,
        res,
    )
    return res
