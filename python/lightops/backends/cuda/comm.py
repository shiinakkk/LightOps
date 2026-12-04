from __future__ import annotations

import torch
import torch.distributed as dist

from lightops.backends.reference.comm import ep_dispatch_ref
from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="tp_allreduce",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp16", "fp32"),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA P2P one-shot AllReduce (csrc/kernels/comm/comm_ops.cu)",
)
def tp_allreduce_cuda(
    tensor: torch.Tensor,
    *,
    peer_buffers: list[torch.Tensor] | None = None,
    group: object | None = None,
    symm_buf: torch.Tensor | None = None,
    symm_group_name: str | None = None,
    symm_hdl: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        symm_buf is not None
        and symm_hdl is not None
        and tensor.dtype == torch.bfloat16
        and symm_buf.dtype == torch.bfloat16
        and tensor.numel() <= symm_buf.numel()
        and (tensor.numel() & 7) == 0
    ):
        import lightops._lightops_C  # noqa: F401

        flat = symm_buf.view(-1)[: tensor.numel()]
        if tensor.data_ptr() != flat.data_ptr() or not tensor.is_contiguous():
            flat.copy_(tensor.reshape(-1))
        res = out if (out is not None and out.is_contiguous() and out.data_ptr() != flat.data_ptr()) else torch.empty_like(tensor)
        torch.ops._lightops_C.light_allreduce(
            list(symm_hdl.buffer_ptrs),
            list(symm_hdl.signal_pad_ptrs),
            int(getattr(symm_hdl, "multicast_ptr", 0)),
            int(symm_hdl.rank),
            int(symm_hdl.world_size),
            res,
        )
        return res

    if (
        symm_buf is not None
        and symm_group_name is not None
        and tensor.dtype == symm_buf.dtype
        and tensor.numel() <= symm_buf.numel()
        and hasattr(torch.ops, "symm_mem")
        and hasattr(torch.ops.symm_mem, "one_shot_all_reduce")
    ):
        flat = symm_buf.view(-1)[: tensor.numel()]
        if tensor.data_ptr() != flat.data_ptr() or not tensor.is_contiguous():
            flat.copy_(tensor.reshape(-1))
        res = torch.ops.symm_mem.one_shot_all_reduce(flat, "sum", symm_group_name).view_as(tensor)
        if out is not None:
            out.copy_(res)
            return out
        return res

    if peer_buffers is not None and len(peer_buffers) >= 2 and len(peer_buffers) <= 8:
        import lightops._lightops_C  # noqa: F401

        res = out if (out is not None and out.is_contiguous()) else tensor
        if not res.is_contiguous():
            res = tensor.contiguous()
        padded: list[torch.Tensor | None] = [p.contiguous() for p in peer_buffers]
        while len(padded) < 8:
            padded.append(None)
        torch.ops._lightops_C.p2p_allreduce(
            padded[0],
            padded[1],
            padded[2],
            padded[3],
            padded[4],
            padded[5],
            padded[6],
            padded[7],
            res,
        )
        if out is not None and out.data_ptr() != res.data_ptr():
            out.copy_(res)
            return out
        return res

    if peer_buffers is not None and len(peer_buffers) == 1:
        src = peer_buffers[0]
        if out is not None:
            if out.data_ptr() != src.data_ptr():
                out.copy_(src)
            return out
        if tensor.data_ptr() != src.data_ptr():
            tensor.copy_(src)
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
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=90,
    graph_safe=False,
    source="LightOps native CUDA EP Dispatch scatter (csrc/kernels/comm/comm_ops.cu)",
)
def ep_dispatch_cuda(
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
    import lightops._lightops_C  # noqa: F401

    m, h = x.shape
    _, k_top = topk_ids.shape
    experts_per_rank = (num_experts + ep_size - 1) // ep_size
    e_start = ep_rank * experts_per_rank
    e_end = min(num_experts, e_start + experts_per_rank)
    num_local = max(0, e_end - e_start)

    flat_e = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1).float()
    flat_tok = torch.arange(m, dtype=torch.int32, device=x.device).unsqueeze(1).expand(m, k_top).reshape(-1)

    local_mask = (flat_e >= e_start) & (flat_e < e_end)
    local_e = (flat_e[local_mask] - e_start).long()
    local_tok = flat_tok[local_mask].contiguous()
    local_w = flat_w[local_mask].contiguous()

    order = torch.argsort(local_e, stable=True)
    sorted_e = local_e[order]
    sorted_tok = local_tok[order].to(torch.int32).contiguous()
    sorted_w = local_w[order].contiguous()

    n_routed = int(sorted_tok.numel())
    dispatched_x = x.new_empty((n_routed, h))
    if n_routed > 0:
        torch.ops._lightops_C.ep_dispatch_scatter(x.contiguous(), sorted_tok, dispatched_x)
    counts = torch.bincount(sorted_e, minlength=num_local).to(torch.int32)
    meta = {
        "num_tokens": m,
        "hidden_size": h,
        "token_ids": sorted_tok,
        "weights": sorted_w,
        "local_experts": sorted_e.to(torch.int32),
        "ep_size": ep_size,
        "ep_rank": ep_rank,
    }
    return dispatched_x, counts, meta


@register_kernel(
    op="ep_combine",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA EP Combine atomic weighted reduce (csrc/kernels/comm/comm_ops.cu)",
)
def ep_combine_cuda(
    expert_out: torch.Tensor,
    meta: dict,
    *,
    group: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    del group
    import lightops._lightops_C  # noqa: F401

    m = int(meta["num_tokens"])
    h = int(meta["hidden_size"])
    res = out if (out is not None and out.is_contiguous()) else expert_out.new_empty((m, h))
    scratch = torch.empty((m, h), dtype=torch.float32, device=expert_out.device)
    torch.ops._lightops_C.ep_combine_reduce(
        expert_out.contiguous(),
        meta["token_ids"].to(torch.int32).contiguous(),
        meta["weights"].float().contiguous(),
        scratch,
        res,
    )
    if out is not None and out.data_ptr() != res.data_ptr():
        out.copy_(res)
        return out
    return res
