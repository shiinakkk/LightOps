from __future__ import annotations

import torch
import torch.distributed as dist

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="tp_allreduce",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch / torch.distributed TP AllReduce reference",
)
def tp_allreduce_ref(
    tensor: torch.Tensor,
    *,
    peer_buffers: list[torch.Tensor] | None = None,
    group: object | None = None,
    symm_buf: torch.Tensor | None = None,
    symm_group_name: str | None = None,
    symm_hdl: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    del symm_buf, symm_group_name, symm_hdl
    if peer_buffers:
        acc = torch.zeros_like(tensor, dtype=torch.float32)
        for p in peer_buffers:
            acc = acc + p.to(tensor.device).float()
        res = acc.to(tensor.dtype)
        if out is not None:
            out.copy_(res)
            return out
        tensor.copy_(res)
        return tensor

    if dist.is_available() and dist.is_initialized():
        ws = dist.get_world_size(group) if group is not None else dist.get_world_size()
        if ws > 1:
            target = out if out is not None else tensor
            if out is not None and out.data_ptr() != tensor.data_ptr():
                out.copy_(tensor)
            dist.all_reduce(target, op=dist.ReduceOp.SUM, group=group)
            return target

    if out is not None:
        if out.data_ptr() != tensor.data_ptr():
            out.copy_(tensor)
        return out
    return tensor


@register_kernel(
    op="ep_dispatch",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch EP Dispatch permutation reference",
)
def ep_dispatch_ref(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    *,
    ep_size: int = 1,
    ep_rank: int = 0,
    group: object | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    del group
    m, h = x.shape
    _, k_top = topk_ids.shape
    experts_per_rank = (num_experts + ep_size - 1) // ep_size
    e_start = ep_rank * experts_per_rank
    e_end = min(num_experts, e_start + experts_per_rank)
    num_local = max(0, e_end - e_start)

    flat_e = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1).float()
    flat_tok = torch.arange(m, device=x.device).unsqueeze(1).expand(m, k_top).reshape(-1)

    local_mask = (flat_e >= e_start) & (flat_e < e_end)
    local_e = (flat_e[local_mask] - e_start).long()
    local_tok = flat_tok[local_mask].long()
    local_w = flat_w[local_mask]

    order = torch.argsort(local_e, stable=True)
    sorted_e = local_e[order]
    sorted_tok = local_tok[order]
    sorted_w = local_w[order]

    dispatched_x = x[sorted_tok].contiguous() if sorted_tok.numel() > 0 else x.new_empty((0, h))
    counts = torch.bincount(sorted_e, minlength=num_local).to(torch.int32)
    meta = {
        "num_tokens": m,
        "hidden_size": h,
        "token_ids": sorted_tok.to(torch.int32),
        "weights": sorted_w,
        "local_experts": sorted_e.to(torch.int32),
        "ep_size": ep_size,
        "ep_rank": ep_rank,
    }
    return dispatched_x, counts, meta


@register_kernel(
    op="ep_combine",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch EP Combine weighted reduction reference",
)
def ep_combine_ref(
    expert_out: torch.Tensor,
    meta: dict,
    *,
    group: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    del group
    m = int(meta["num_tokens"])
    h = int(meta["hidden_size"])
    tok_ids = meta["token_ids"].long()
    weights = meta["weights"].float()

    acc = torch.zeros((m, h), dtype=torch.float32, device=expert_out.device)
    if tok_ids.numel() > 0:
        acc.index_add_(0, tok_ids, expert_out.float() * weights.unsqueeze(-1))
    res = acc.to(expert_out.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
