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
