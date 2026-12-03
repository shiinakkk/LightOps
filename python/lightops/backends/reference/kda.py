from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="kda_recurrent_decode",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch KDA recurrent decode golden reference",
)
def kda_recurrent_decode_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    scale: float | None = None,
    safe_gate: bool = True,
    safe_gate_lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    use_qk_l2norm: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for 1-step KDA recurrent decode.

    State layout: ssm_state [num_slots, H, V, K] (V-major, K contiguous).
    """
    b_sz, h, k_dim = q.shape
    v_dim = v.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(k_dim)

    res = torch.empty((b_sz, h, v_dim), dtype=q.dtype, device=q.device)
    exp_A = torch.exp(A_log.float()).view(1, h, 1)
    dt_b = dt_bias.float().view(1, h, k_dim)

    qf = q.float()
    kf = k.float()
    vf = v.float()
    af = a.float()
    bf = b_gate.float()

    if use_qk_l2norm:
        qf = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf * scale

    x = af + dt_b
    if safe_gate:
        g = safe_gate_lower_bound * torch.sigmoid(exp_A * x)
    else:
        g = -exp_A * F.softplus(x, beta=1.0, threshold=20.0)
    decay = torch.exp(g)  # [B, H, K]
    beta = beta_scale * torch.sigmoid(bf)  # [B, H]

    for bi in range(b_sz):
        slot = int(cache_indices[bi].item())
        if slot < 0:
            res[bi].zero_()
            continue
        state = ssm_state[slot].float()  # [H, V, K]
        state = state * decay[bi].unsqueeze(1)  # [H, V, K]
        v_pred = torch.einsum("hvk,hk->hv", state, kf[bi])
        v_delta = (vf[bi] - v_pred) * beta[bi].unsqueeze(-1)
        state = state + torch.einsum("hv,hk->hvk", v_delta, kf[bi])
        ssm_state[slot].copy_(state.to(ssm_state.dtype))
        o_bi = torch.einsum("hvk,hk->hv", state, qf[bi])
        res[bi].copy_(o_bi.to(q.dtype))

    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="causal_conv1d_update",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch causal conv1d decode update golden reference",
)
def causal_conv1d_update_ref(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for width-4 causal conv1d decode update + in-place state shift."""
    b_sz, d = x.shape
    state_w = conv_state.shape[2]
    res = torch.empty_like(x)
    wf = weight.squeeze(1).float() if weight.ndim == 3 else weight.float()
    bf = bias.float() if bias is not None else None

    for bi in range(b_sz):
        slot = int(cache_indices[bi].item())
        if slot < 0:
            res[bi].zero_()
            continue
        st = conv_state[slot]  # [D, state_w]
        off = 1 if state_w == 4 else 0
        prev3 = st[:, off : off + 3].float()
        x_cur = x[bi].float()
        if state_w == 4:
            st[:, 0:3].copy_(prev3.to(st.dtype))
            st[:, 3].copy_(x[bi])
        else:
            st[:, 0:2].copy_(prev3[:, 1:3].to(st.dtype))
            st[:, 2].copy_(x[bi])
        win = torch.cat([prev3, x_cur.unsqueeze(-1)], dim=-1)  # [D, 4]
        y = (win * wf).sum(dim=-1)
        if bf is not None:
            y = y + bf
        if apply_silu:
            y = F.silu(y)
        res[bi].copy_(y.to(x.dtype))

    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="kda_chunk_prefill",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill",),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch KDA prefill golden reference (exact recurrent)",
)
def kda_chunk_prefill_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_index: int = 0,
    *,
    scale: float | None = None,
    safe_gate: bool = True,
    safe_gate_lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    use_qk_l2norm: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact sequential golden reference for KDA prefill."""
    t_len, h, k_dim = q.shape
    v_dim = v.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(k_dim)
    res = torch.empty((t_len, h, v_dim), dtype=q.dtype, device=q.device)
    idx = torch.tensor([cache_index], dtype=torch.int32, device=q.device)
    for t in range(t_len):
        res[t : t + 1] = kda_recurrent_decode_ref(
            q[t : t + 1],
            k[t : t + 1],
            v[t : t + 1],
            a[t : t + 1],
            b_gate[t : t + 1],
            A_log,
            dt_bias,
            ssm_state,
            idx,
            scale=scale,
            safe_gate=safe_gate,
            safe_gate_lower_bound=safe_gate_lower_bound,
            beta_scale=beta_scale,
            use_qk_l2norm=use_qk_l2norm,
        )
    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="causal_conv1d_prefill",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill",),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch width-4 causal conv1d prefill reference",
)
def causal_conv1d_prefill_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_state: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for width-4 causal conv1d prefill."""
    is_3d = x.ndim == 3
    if is_3d:
        b_sz, t_seq, d = x.shape
        x_flat = x.reshape(b_sz * t_seq, d)
        seq_ranges = [(bi * t_seq, (bi + 1) * t_seq) for bi in range(b_sz)]
    else:
        t_tot, d = x.shape
        x_flat = x
        if cu_seqlens is not None:
            cu = cu_seqlens.tolist()
            seq_ranges = [(int(cu[bi]), int(cu[bi + 1])) for bi in range(len(cu) - 1)]
        else:
            seq_ranges = [(0, t_tot)]

    wf = weight.squeeze(1).float() if weight.ndim == 3 else weight.float()
    bf = bias.float() if bias is not None else None
    res = torch.empty_like(x_flat)

    for bi, (t0, t1) in enumerate(seq_ranges):
        seq_len = t1 - t0
        if seq_len <= 0:
            continue
        x_seq = x_flat[t0:t1].float()  # [L, D]
        pad = torch.zeros((3, d), dtype=torch.float32, device=x.device)
        x_pad = torch.cat([pad, x_seq], dim=0)  # [L + 3, D]
        win = torch.stack(
            [x_pad[0:seq_len], x_pad[1 : seq_len + 1], x_pad[2 : seq_len + 2], x_pad[3 : seq_len + 3]],
            dim=-1,
        )  # [L, D, 4]
        y = (win * wf.unsqueeze(0)).sum(dim=-1)
        if bf is not None:
            y = y + bf.unsqueeze(0)
        if apply_silu:
            y = F.silu(y)
        res[t0:t1].copy_(y.to(x.dtype))

        if conv_state is not None:
            slot = int(cache_indices[bi].item()) if cache_indices is not None else bi
            if slot >= 0:
                state_w = conv_state.shape[2]
                tail = x_pad[seq_len + 3 - state_w : seq_len + 3].t().to(conv_state.dtype)
                conv_state[slot].copy_(tail)

    res_shaped = res.view_as(x)
    if out is not None:
        out.copy_(res_shaped)
        return out
    return res_shaped


@register_kernel(
    op="kda_replayssm_verify",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("verify",),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch KDA ReplaySSM speculative verify reference",
)
def kda_replayssm_verify_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    accept_lens: torch.Tensor | None = None,
    commit_last: bool = False,
    step_states: torch.Tensor | None = None,
    scale: float | None = None,
    safe_gate: bool = True,
    safe_gate_lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    use_qk_l2norm: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for S-step speculative verify + ReplaySSM rollback/commit."""
    b_sz, s_len, h, k_dim = q.shape
    v_dim = v.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(k_dim)

    res = torch.zeros((b_sz, s_len, h, v_dim), dtype=q.dtype, device=q.device)
    work_state = ssm_state.clone()
    one_slot = torch.zeros((1,), dtype=torch.int32, device=q.device)

    for bi in range(b_sz):
        slot = int(cache_indices[bi].item())
        if slot < 0:
            continue
        one_slot[0] = slot
        acc_len = (
            max(0, min(s_len, int(accept_lens[bi].item())))
            if accept_lens is not None
            else (s_len if commit_last else 0)
        )
        committed = work_state[slot].clone()
        for t in range(s_len):
            res[bi : bi + 1, t] = kda_recurrent_decode_ref(
                q[bi : bi + 1, t],
                k[bi : bi + 1, t],
                v[bi : bi + 1, t],
                a[bi : bi + 1, t],
                b_gate[bi : bi + 1, t],
                A_log,
                dt_bias,
                work_state,
                one_slot,
                scale=scale,
                safe_gate=safe_gate,
                safe_gate_lower_bound=safe_gate_lower_bound,
                beta_scale=beta_scale,
                use_qk_l2norm=use_qk_l2norm,
            )
            if step_states is not None:
                step_states[bi, t].copy_(work_state[slot].to(step_states.dtype))
            if (t + 1) == acc_len:
                committed = work_state[slot].clone()
        if acc_len > 0:
            ssm_state[slot].copy_(committed)

    if out is not None:
        out.copy_(res)
        return out
    return res
