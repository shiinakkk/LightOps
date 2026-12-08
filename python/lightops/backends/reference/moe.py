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


@register_kernel(
    op="moe_masked_scatter_fp8",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch MoE masked FP8 scatter reference",
)
def moe_masked_scatter_fp8_ref(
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
    m, h = x_fp8.shape
    k_top = topk_ids.shape[1]
    dev = x_fp8.device
    o_fp8 = out_fp8 if out_fp8 is not None else torch.empty((num_experts, m_max, h), dtype=torch.float8_e4m3fn, device=dev)
    o_sc = out_scale if out_scale is not None else torch.empty((num_experts, m_max, x_scale.shape[1]), dtype=torch.float32, device=dev)
    mm = masked_m if masked_m is not None else torch.zeros((num_experts,), dtype=torch.int32, device=dev)
    mm.zero_()
    sp = slot_pos if slot_pos is not None else torch.full((m, k_top), -1, dtype=torch.int32, device=dev)
    ids_cpu = topk_ids.cpu().tolist()
    counts = [0] * num_experts
    for mi in range(m):
        for ki in range(k_top):
            e = int(ids_cpu[mi][ki])
            if 0 <= e < num_experts and counts[e] < m_max:
                s = counts[e]
                counts[e] += 1
                sp[mi, ki] = s
                o_fp8[e, s].copy_(x_fp8[mi])
                o_sc[e, s].copy_(x_scale[mi])
    mm.copy_(torch.tensor(counts, dtype=torch.int32, device=dev))
    return o_fp8, o_sc, mm, sp


@register_kernel(
    op="moe_masked_combine",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch MoE masked weighted combine reference",
)
def moe_masked_combine_ref(
    w2_out: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_pos: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k_top = topk_ids.shape
    h = w2_out.shape[-1]
    acc = shared_out.float().clone() if shared_out is not None else torch.zeros((m, h), dtype=torch.float32, device=w2_out.device)
    e_idx = topk_ids.clamp(min=0).long()
    s_idx = slot_pos.clamp(min=0).long()
    valid = (topk_ids >= 0) & (slot_pos >= 0)
    gathered = w2_out[e_idx, s_idx].float()  # [M, K, H]
    w = (topk_weights.float() * valid.float()).unsqueeze(-1)
    acc = acc + (gathered * w).sum(dim=1)
    res = acc.to(w2_out.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="moe_fp8_w2_combine",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch MoE W2 FP8 GEMM + weighted combine reference",
)
def moe_fp8_w2_combine_ref(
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
    from lightops.backends.reference.gemm import fp8_block_gemm_ref

    m, k_top = topk_ids.shape
    n = b_fp8.shape[1]
    acc = shared_out.float().clone() if shared_out is not None else torch.zeros((m, n), dtype=torch.float32, device=a_fp8.device)
    for mi in range(m):
        for ki in range(k_top):
            e = int(topk_ids[mi, ki].item())
            s = int(slot_pos[mi, ki].item())
            if e < 0 or s < 0:
                continue
            y_e = fp8_block_gemm_ref(a_fp8[e, s : s + 1], a_scale[e, s : s + 1], b_fp8[e], b_scale[e])
            acc[mi] += topk_weights[mi, ki].float() * y_e[0].float()
    res = acc.to(torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="moe_contiguous_permute_fp8",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill",),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch 128-aligned contiguous FP8 MoE permute reference",
)
def moe_contiguous_permute_fp8_ref(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    *,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, h = x_fp8.shape
    k_top = topk_ids.shape[1]
    dev = x_fp8.device

    flat_ids = topk_ids.reshape(-1).long()
    valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
    scatter_map_flat = torch.full((m * k_top,), -1, dtype=torch.int32, device=dev)
    valid_pos = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
    if valid_pos.numel() == 0:
        return (
            torch.empty((0, h), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty((0, x_scale.shape[1]), dtype=torch.float32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            scatter_map_flat.view(m, k_top),
        )

    valid_e = flat_ids[valid_pos]
    counts = torch.bincount(valid_e, minlength=num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    total_rows = int(padded.sum().item())

    offsets = torch.cumsum(padded, dim=0) - padded
    cum_counts = torch.cumsum(counts, dim=0) - counts

    order = torch.argsort(valid_e, stable=True)
    orig_flat_idx = valid_pos[order]
    sorted_e = valid_e[order]
    local_j = torch.arange(valid_pos.numel(), device=dev, dtype=torch.long) - cum_counts[sorted_e]
    dst_rows = offsets[sorted_e] + local_j
    src_toks = orig_flat_idx // k_top

    out_fp8 = torch.zeros((total_rows, h), dtype=torch.float8_e4m3fn, device=dev)
    out_sc = torch.ones((total_rows, x_scale.shape[1]), dtype=torch.float32, device=dev)
    out_fp8[dst_rows] = x_fp8[src_toks]
    out_sc[dst_rows] = x_scale[src_toks]

    scatter_map_flat[orig_flat_idx] = dst_rows.to(torch.int32)
    m_indices = torch.repeat_interleave(
        torch.arange(num_experts, dtype=torch.int32, device=dev), padded
    )
    return out_fp8, out_sc, m_indices, scatter_map_flat.view(m, k_top)


@register_kernel(
    op="moe_contiguous_unpermute",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill",),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch contiguous MoE weighted unpermute reference",
)
def moe_contiguous_unpermute_ref(
    w2_out: torch.Tensor,
    scatter_map: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k_top = scatter_map.shape
    h = shared_out.shape[-1] if shared_out is not None else w2_out.shape[-1]
    dtype = shared_out.dtype if shared_out is not None else w2_out.dtype
    dev = scatter_map.device
    acc = shared_out.float().clone() if shared_out is not None else torch.zeros((m, h), dtype=torch.float32, device=dev)
    if w2_out.shape[0] > 0:
        valid = scatter_map >= 0
        idx = scatter_map.clamp(min=0).long()
        gathered = w2_out[idx].float()  # [M, K, H]
        w = (topk_weights.float() * valid.float()).unsqueeze(-1)
        acc = acc + (gathered * w).sum(dim=1)
    res = acc.to(dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
