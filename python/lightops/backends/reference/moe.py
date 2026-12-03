from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="moe_topk_route",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch MoE sigmoid + noaux_tc bias Top-K router reference",
)
def moe_topk_route_ref(
    router_logits: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    topk: int = 8,
    routed_scaling_factor: float = 2.5,
    renormalize: bool = True,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Golden reference for GLM-5.3-Flash sigmoid noaux_tc MoE router."""
    probs = torch.sigmoid(router_logits.float())
    choice = probs + bias.float().unsqueeze(0) if bias is not None else probs
    idx = torch.topk(choice, k=topk, dim=-1).indices
    w = probs.gather(-1, idx)
    if renormalize:
        denom = w.sum(dim=-1, keepdim=True)
        w = torch.where(denom > 0, w / (denom + 1e-20), torch.full_like(w, 1.0 / topk))
    w = w * routed_scaling_factor
    ids = idx.to(torch.int32)

    if topk_weights is not None:
        topk_weights.copy_(w)
        w = topk_weights
    if topk_ids is not None:
        topk_ids.copy_(ids)
        ids = topk_ids
    return w, ids
