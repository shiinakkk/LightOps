from __future__ import annotations

import pytest
import torch

import lightops
from tests.conftest import assert_cuda_graph_safe, available_backends_for


def test_all_isa_ops_exported_and_registered() -> None:
    expected = (
        "rms_norm",
        "causal_conv1d_prefill",
        "causal_conv1d_update",
        "kda_chunk_prefill",
        "kda_recurrent_decode",
        "kda_replayssm_verify",
        "dsa_indexer_topk",
        "dsa_sparse_mla_decode",
        "dsa_sparse_mla_prefill",
        "indexer_rope_write_paged_kv",
        "mtp_verify_accept",
        "sample_tokens",
        "tp_allreduce",
        "ep_dispatch",
        "ep_combine",
        "hicache_dma_transfer",
    )
    isa = lightops.ops.list_isa()
    registered = lightops.list_kernels()
    for name in expected:
        assert name in isa, f"Missing ISA registration: {name}"
        assert hasattr(lightops.ops, name), f"Missing Python API: lightops.ops.{name}"
        assert name in registered and "reference" in registered[name], (
            f"Missing reference backend for {name}"
        )


@pytest.mark.parametrize("shape", [(1, 128), (16, 512), (4, 6, 1024)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rms_norm_all_backends(
    device: torch.device, shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    x = torch.randn(shape, dtype=dtype, device=device)
    w = torch.randn((shape[-1],), dtype=dtype, device=device)
    ref = lightops.ops.rms_norm(x, w, eps=1e-5, backend="reference")

    for backend in available_backends_for("rms_norm"):
        out = lightops.ops.rms_norm(x, w, eps=1e-5, backend=backend)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
        if device.type == "cuda":
            buf = torch.empty_like(x)
            assert_cuda_graph_safe(
                lambda: lightops.ops.rms_norm(x, w, eps=1e-5, out=buf, backend=backend)
            )


@pytest.mark.parametrize("varlen", [False, True])
def test_causal_conv1d_prefill_all_backends(device: torch.device, varlen: bool) -> None:
    d = 256
    w = torch.randn((d, 4), dtype=torch.bfloat16, device=device) * 0.25
    b = torch.randn((d,), dtype=torch.bfloat16, device=device) * 0.1
    if varlen:
        x = torch.randn((19, d), dtype=torch.bfloat16, device=device)
        cu = torch.tensor([0, 7, 19], dtype=torch.int32, device=device)
        indices = torch.tensor([2, 0], dtype=torch.int32, device=device)
    else:
        x = torch.randn((2, 11, d), dtype=torch.bfloat16, device=device)
        cu = None
        indices = torch.tensor([2, 0], dtype=torch.int32, device=device)

    ref_state = torch.zeros((4, d, 4), dtype=torch.bfloat16, device=device)
    ref = lightops.ops.causal_conv1d_prefill(
        x, w, conv_state=ref_state, cache_indices=indices, cu_seqlens=cu, bias=b, backend="reference"
    )

    # Verify seamless prefill -> causal_conv1d_update handoff!
    step_x = torch.randn((2, d), dtype=torch.bfloat16, device=device)
    ref_next = lightops.ops.causal_conv1d_update(
        step_x, ref_state.clone(), w, indices, bias=b, backend="reference"
    )

    for backend in available_backends_for("causal_conv1d_prefill"):
        st = torch.zeros((4, d, 4), dtype=torch.bfloat16, device=device)
        out = lightops.ops.causal_conv1d_prefill(
            x, w, conv_state=st, cache_indices=indices, cu_seqlens=cu, bias=b, backend=backend
        )
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(st, ref_state, rtol=2e-2, atol=2e-2)
        nxt = lightops.ops.causal_conv1d_update(
            step_x, st, w, indices, bias=b, backend="reference"
        )
        torch.testing.assert_close(nxt, ref_next, rtol=2e-2, atol=2e-2)


def test_kda_replayssm_verify_all_backends(device: torch.device) -> None:
    b_sz, s_len, h, k_dim = 2, 6, 4, 128
    q = torch.randn((b_sz, s_len, h, k_dim), dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn((b_sz, s_len, h, k_dim), dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn((b_sz, s_len, h, k_dim), dtype=torch.bfloat16, device=device) * 0.2
    a = torch.randn((b_sz, s_len, h, k_dim), dtype=torch.bfloat16, device=device) * 0.1
    b_g = torch.randn((b_sz, s_len, h), dtype=torch.bfloat16, device=device) * 0.1
    a_log = torch.zeros((h,), dtype=torch.float32, device=device)
    dt_b = torch.zeros((h, k_dim), dtype=torch.float32, device=device)

    init_state = torch.randn((4, h, k_dim, k_dim), dtype=torch.float32, device=device) * 0.1
    cache_indices = torch.tensor([1, 3], dtype=torch.int32, device=device)
    accept_lens = torch.tensor([2, 5], dtype=torch.int32, device=device)

    # 1. Non-committing verify should preserve init_state
    ref_state = init_state.clone()
    ref_out = lightops.ops.kda_replayssm_verify(
        q, k, v, a, b_g, a_log, dt_b, ref_state, cache_indices, backend="reference"
    )
    torch.testing.assert_close(ref_state, init_state)

    # 2. Selective ReplaySSM commit at accept_lens=[2, 5]
    ref_commit_state = init_state.clone()
    lightops.ops.kda_replayssm_verify(
        q, k, v, a, b_g, a_log, dt_b, ref_commit_state, cache_indices,
        accept_lens=accept_lens, backend="reference",
    )

    for backend in available_backends_for("kda_replayssm_verify"):
        st = init_state.clone()
        out = lightops.ops.kda_replayssm_verify(
            q, k, v, a, b_g, a_log, dt_b, st, cache_indices, backend=backend
        )
        torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(st, init_state)

        st_c = init_state.clone()
        out_c = lightops.ops.kda_replayssm_verify(
            q, k, v, a, b_g, a_log, dt_b, st_c, cache_indices,
            accept_lens=accept_lens, backend=backend,
        )
        torch.testing.assert_close(out_c, ref_out, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(st_c, ref_commit_state, rtol=2e-2, atol=2e-2)

        if device.type == "cuda" and backend != "reference":
            buf = torch.empty_like(out)
            assert_cuda_graph_safe(
                lambda: lightops.ops.kda_replayssm_verify(
                    q, k, v, a, b_g, a_log, dt_b, st, cache_indices, out=buf, backend=backend
                )
            )


@pytest.mark.parametrize("interleaved", [True, False])
def test_indexer_rope_write_paged_kv_all_backends(
    device: torch.device, interleaved: bool
) -> None:
    t_len, h_idx, d_idx, d_lat = 5, 8, 128, 512
    rope_half = 32
    max_pos, num_pages, page_size = 64, 4, 16

    q_idx = torch.randn((t_len, h_idx, d_idx), dtype=torch.bfloat16, device=device)
    k_idx = torch.randn((t_len, d_idx), dtype=torch.bfloat16, device=device)
    kv_lat = torch.randn((t_len, d_lat), dtype=torch.bfloat16, device=device)
    angles = torch.randn((max_pos, rope_half), dtype=torch.float32, device=device)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    positions = torch.tensor([0, 3, 17, 2, 11], dtype=torch.int32, device=device)
    slot_mapping = torch.tensor([5, 19, -1, 33, 62], dtype=torch.int32, device=device)

    ref_kc = torch.zeros((num_pages, page_size, d_idx), dtype=torch.bfloat16, device=device)
    ref_lcache = torch.zeros((num_pages, page_size, d_lat), dtype=torch.bfloat16, device=device)
    ref_q = lightops.ops.indexer_rope_write_paged_kv(
        q_idx, k_idx, cos, sin, positions, ref_kc, slot_mapping,
        kv_latent=kv_lat, kv_cache=ref_lcache, interleaved=interleaved, backend="reference",
    )

    for backend in available_backends_for("indexer_rope_write_paged_kv"):
        kc = torch.zeros_like(ref_kc)
        lc = torch.zeros_like(ref_lcache)
        out_q = lightops.ops.indexer_rope_write_paged_kv(
            q_idx, k_idx, cos, sin, positions, kc, slot_mapping,
            kv_latent=kv_lat, kv_cache=lc, interleaved=interleaved, backend=backend,
        )
        torch.testing.assert_close(out_q, ref_q, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(kc, ref_kc, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(lc, ref_lcache, rtol=2e-2, atol=2e-2)
        if device.type == "cuda" and backend != "reference":
            buf_q = torch.empty_like(ref_q)
            assert_cuda_graph_safe(
                lambda: lightops.ops.indexer_rope_write_paged_kv(
                    q_idx, k_idx, cos, sin, positions, kc, slot_mapping,
                    kv_latent=kv_lat, kv_cache=lc, interleaved=interleaved,
                    out_q=buf_q, backend=backend,
                )
            )


def test_sample_tokens_and_mtp_verify_accept(device: torch.device) -> None:
    vocab = 154880 if device.type == "cuda" else 4096
    logits = torch.randn((4, vocab), dtype=torch.bfloat16, device=device)
    ref_tok = lightops.ops.sample_tokens(logits, temperature=0.0, backend="reference")

    for backend in available_backends_for("sample_tokens"):
        tok = lightops.ops.sample_tokens(logits, temperature=0.0, backend=backend)
        assert torch.equal(tok, ref_tok)
        u = torch.tensor([0.1, 0.4, 0.7, 0.9], device=device)
        s_tok = lightops.ops.sample_tokens(
            logits[:, :512], temperature=0.8, top_k=32, top_p=0.9, uniform_samples=u, backend=backend
        )
        assert s_tok.shape == (4,) and s_tok.dtype == torch.int32
        if device.type == "cuda":
            buf = torch.empty((4,), dtype=torch.int32, device=device)
            assert_cuda_graph_safe(
                lambda: lightops.ops.sample_tokens(
                    logits, temperature=0.0, out=buf, backend=backend
                )
            )

    b_sz, k_draft = 3, 5
    tgt_logits = torch.randn((b_sz, k_draft + 1, min(vocab, 8192)), dtype=torch.bfloat16, device=device)
    tgt_argmax = torch.argmax(tgt_logits, dim=-1).to(torch.int32)
    draft_ids = tgt_argmax[:, :k_draft].clone()
    draft_ids[0, 2] = (draft_ids[0, 2] + 1) % tgt_logits.shape[-1]  # match 2
    draft_ids[1, 0] = (draft_ids[1, 0] + 1) % tgt_logits.shape[-1]  # match 0
    # row 2 matches all 5

    ref_t, ref_l, ref_b = lightops.ops.mtp_verify_accept(
        draft_ids, tgt_logits, temperature=0.0, backend="reference"
    )
    assert ref_l.tolist() == [3, 1, 6]

    for backend in available_backends_for("mtp_verify_accept"):
        tok, alen, bonus = lightops.ops.mtp_verify_accept(
            draft_ids, tgt_logits, temperature=0.0, backend=backend
        )
        assert torch.equal(tok, ref_t)
        assert torch.equal(alen, ref_l)
        assert torch.equal(bonus, ref_b)


def test_comm_ops_all_backends(device: torch.device) -> None:
    peers = [torch.randn((8, 512), dtype=torch.bfloat16, device=device) for _ in range(4)]
    ref_ar = lightops.ops.tp_allreduce(
        peers[0].clone(), peer_buffers=peers, backend="reference"
    )
    for backend in available_backends_for("tp_allreduce"):
        out_buf = torch.empty_like(peers[0])
        act = lightops.ops.tp_allreduce(
            peers[0].clone(), peer_buffers=peers, out=out_buf, backend=backend
        )
        torch.testing.assert_close(act, ref_ar, rtol=2e-2, atol=2e-2)
        if device.type == "cuda":
            assert_cuda_graph_safe(
                lambda: lightops.ops.tp_allreduce(
                    peers[0], peer_buffers=peers, out=out_buf, backend=backend
                )
            )

    x = torch.randn((6, 128), dtype=torch.bfloat16, device=device)
    topk_ids = torch.randint(0, 8, (6, 2), dtype=torch.int32, device=device)
    topk_w = torch.softmax(torch.randn((6, 2), dtype=torch.float32, device=device), dim=-1)
    dx_ref, cnt_ref, meta_ref = lightops.ops.ep_dispatch(x, topk_ids, topk_w, 8, backend="reference")
    comb_ref = lightops.ops.ep_combine(dx_ref, meta_ref, backend="reference")

    for backend in available_backends_for("ep_dispatch"):
        dx, cnt, meta = lightops.ops.ep_dispatch(x, topk_ids, topk_w, 8, backend=backend)
        torch.testing.assert_close(dx, dx_ref)
        assert torch.equal(cnt, cnt_ref)
        comb = lightops.ops.ep_combine(dx, meta, backend=backend)
        torch.testing.assert_close(comb, comb_ref, rtol=2e-2, atol=2e-2)


def test_hicache_dma_transfer_all_backends(device: torch.device) -> None:
    src = torch.randint(0, 250, (16, 64, 512), dtype=torch.uint8, device=device)
    dst = torch.zeros((16, 64, 512), dtype=torch.uint8, device=device)
    src_ids = torch.tensor([1, 2, 3, 7, 10, 11], dtype=torch.int64, device=device)
    dst_ids = torch.tensor([4, 5, 6, 0, 8, 9], dtype=torch.int64, device=device)

    for backend in available_backends_for("hicache_dma_transfer"):
        dst.zero_()
        lightops.ops.hicache_dma_transfer(src, dst, src_ids, dst_ids, backend=backend)
        torch.testing.assert_close(dst[dst_ids], src[src_ids])

    if device.type == "cuda":
        host_dst = torch.zeros((16, 64, 512), dtype=torch.uint8, pin_memory=True)
        for backend in available_backends_for("hicache_dma_transfer"):
            host_dst.zero_()
            lightops.ops.hicache_dma_transfer(src, host_dst, src_ids, dst_ids, backend=backend)
            torch.cuda.synchronize()
            torch.testing.assert_close(host_dst[dst_ids.cpu()], src[src_ids].cpu())


def test_fp8_dynamic_quant(device: torch.device) -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 256, device=device, dtype=torch.bfloat16)
    ref_q, ref_s = lightops.ops.fp8_dynamic_quant(x, backend="reference")
    for backend in available_backends_for("fp8_dynamic_quant"):
        q, s = lightops.ops.fp8_dynamic_quant(x, backend=backend)
        torch.testing.assert_close(q.float(), ref_q.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(s, ref_s, atol=1e-5, rtol=1e-5)


def test_silu_and_mul_fp8_quant_masked(device: torch.device) -> None:
    torch.manual_seed(1)
    gu = torch.randn(8, 16, 512, device=device, dtype=torch.bfloat16)
    masked_m = torch.tensor([1, 0, 2, 0, 1, 0, 0, 1], dtype=torch.int32, device=device)
    ref_q, ref_s = lightops.ops.silu_and_mul_fp8_quant(gu, masked_m=masked_m, backend="reference")
    for backend in available_backends_for("silu_and_mul_fp8_quant"):
        q, s = lightops.ops.silu_and_mul_fp8_quant(gu, masked_m=masked_m, backend=backend)
        for g in range(8):
            cnt = int(masked_m[g].item())
            if cnt > 0:
                torch.testing.assert_close(q[g, :cnt].float(), ref_q[g, :cnt].float(), atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(s[g, :cnt], ref_s[g, :cnt], atol=1e-5, rtol=1e-5)


def test_moe_masked_scatter_and_combine(device: torch.device) -> None:
    torch.manual_seed(2)
    x = torch.randn(2, 256, device=device, dtype=torch.bfloat16)
    x_fp8, x_sc = lightops.ops.fp8_dynamic_quant(x, backend="reference")
    topk_ids = torch.tensor([[1, 3, 5, 7], [0, 3, 4, 6]], dtype=torch.int32, device=device)
    topk_w = torch.softmax(torch.randn(2, 4, device=device, dtype=torch.float32), dim=-1)
    shared = torch.randn(2, 256, device=device, dtype=torch.bfloat16)

    for backend in available_backends_for("moe_masked_scatter_fp8"):
        a_fp8, a_sc, masked_m, slot_pos = lightops.ops.moe_masked_scatter_fp8(
            x_fp8, x_sc, topk_ids, 8, 16, backend=backend
        )
        assert int(masked_m.sum().item()) == 8
        for m in range(2):
            for k in range(4):
                e = int(topk_ids[m, k].item())
                s = int(slot_pos[m, k].item())
                assert torch.equal(a_fp8[e, s], x_fp8[m])
                assert torch.equal(a_sc[e, s], x_sc[m])

    w2_out = torch.randn(8, 16, 256, device=device, dtype=torch.bfloat16)
    ref_comb = lightops.ops.moe_masked_combine(w2_out, topk_ids, topk_w, slot_pos, shared_out=shared, backend="reference")
    for backend in available_backends_for("moe_masked_combine"):
        out = lightops.ops.moe_masked_combine(w2_out, topk_ids, topk_w, slot_pos, shared_out=shared, backend=backend)
        torch.testing.assert_close(out, ref_comb, atol=2e-2, rtol=2e-2)


def test_bf16_gemm(device: torch.device) -> None:
    torch.manual_seed(3)
    for m, n, k in [(1, 64, 128), (1, 320, 256), (4, 512, 256)]:
        a = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.1
        b = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.1
        ref = lightops.ops.bf16_gemm(a, b, backend="reference")
        for backend in available_backends_for("bf16_gemm"):
            out = lightops.ops.bf16_gemm(a, b, backend=backend)
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
