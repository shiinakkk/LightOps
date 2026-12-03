from __future__ import annotations

import pytest
import torch

import lightops
from lightops.common.contract import TensorSpec, validate_tensor
from lightops.common.workspace import Workspace
from tests.conftest import assert_cuda_graph_safe, available_backends_for


def test_registry_and_policy_resolution() -> None:
    registered = lightops.list_kernels()
    assert "silu_and_mul_fp8_quant" in registered
    assert {"cuda", "triton", "reference"}.issubset(set(registered["silu_and_mul_fp8_quant"]))

    entry = lightops.resolve_backend("silu_and_mul_fp8_quant", backend="reference")
    assert entry.backend == "reference"
    assert entry.graph_safe is True


def test_workspace_slice_and_overflow(device: torch.device) -> None:
    ws = Workspace.allocate(4096, device=device)
    t1 = ws.slice((16, 16), torch.float32)
    t2 = ws.slice((32,), torch.bfloat16)
    assert t1.shape == (16, 16)
    assert t2.shape == (32,)
    assert t1.data_ptr() % 256 == 0
    assert t2.data_ptr() % 256 == 0

    ws.reset()
    with pytest.raises(RuntimeError, match="Workspace overflow"):
        ws.slice((2048,), torch.float32)


def test_tensor_contract_validation(device: torch.device) -> None:
    spec = TensorSpec(name="x", ndim=2, dtypes=(torch.bfloat16,), last_dim_multiple=128)
    ok = torch.empty((4, 256), dtype=torch.bfloat16, device=device)
    validate_tensor(ok, spec, force=True)

    bad = torch.empty((4, 100), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="not divisible by 128"):
        validate_tensor(bad, spec, force=True)


@pytest.mark.parametrize("M,D", [(1, 256), (17, 1024), (64, 2304)])
def test_silu_and_mul_fp8_quant_all_backends(
    device: torch.device, M: int, D: int
) -> None:
    gate_up = torch.randn((M, 2 * D), dtype=torch.bfloat16, device=device)
    ref_fp8, ref_scale = lightops.ops.silu_and_mul_fp8_quant(gate_up, backend="reference")
    ref_deq = (ref_fp8.float().view(M, D // 128, 128) * ref_scale.unsqueeze(-1)).view(M, D)

    for backend in available_backends_for("silu_and_mul_fp8_quant"):
        out_fp8, out_scale = lightops.ops.silu_and_mul_fp8_quant(gate_up, backend=backend)
        assert out_fp8.shape == (M, D)
        assert out_fp8.dtype == torch.float8_e4m3fn
        assert out_scale.shape == (M, D // 128)
        assert out_scale.dtype == torch.float32

        act_deq = (out_fp8.float().view(M, D // 128, 128) * out_scale.unsqueeze(-1)).view(M, D)
        torch.testing.assert_close(act_deq, ref_deq, rtol=1e-2, atol=1e-2)

        if device.type == "cuda":
            buf_fp8 = torch.empty_like(out_fp8)
            buf_scale = torch.empty_like(out_scale)
            assert_cuda_graph_safe(
                lambda: lightops.ops.silu_and_mul_fp8_quant(
                    gate_up, out_fp8=buf_fp8, out_scale=buf_scale, backend=backend
                )
            )


def test_shadow_verify_mode(monkeypatch: pytest.MonkeyPatch, device: torch.device) -> None:
    monkeypatch.setenv("LIGHTOPS_VERIFY_REF", "1")
    gate_up = torch.randn((8, 512), dtype=torch.bfloat16, device=device)
    out_fp8, out_scale = lightops.ops.silu_and_mul_fp8_quant(gate_up)
    assert out_fp8.shape == (8, 256)
    assert out_scale.shape == (8, 2)


def test_rms_norm_reference(device: torch.device) -> None:
    x = torch.randn((4, 128), dtype=torch.bfloat16, device=device)
    w = torch.ones((128,), dtype=torch.bfloat16, device=device)
    y = lightops.ops.rms_norm(x, w, backend="reference")
    assert y.shape == x.shape
    assert y.dtype == x.dtype


def test_isa_registry_and_fusion_lookup(device: torch.device) -> None:
    isa = lightops.ops.list_isa()
    for required in (
        "embedding",
        "bf16_gemm",
        "fp8_block_gemm",
        "fp8_grouped_gemm_contiguous",
        "fp8_grouped_gemm_masked",
        "kda_chunk_prefill",
        "kda_recurrent_decode",
        "kda_replayssm_verify",
        "dsa_sparse_mla_prefill",
        "dsa_sparse_mla_decode",
        "silu_and_mul_fp8_quant",
        "mhc4_pre_norm_fp8_quant",
        "tp_allreduce",
    ):
        assert required in isa

    fused = lightops.ops.find_fused_op(("silu_and_mul", "fp8_dynamic_quant"))
    assert fused is not None and fused.name == "silu_and_mul_fp8_quant"

    ids = torch.tensor([1, 2, 3], dtype=torch.long, device=device)
    emb_w = torch.randn((16, 64), dtype=torch.bfloat16, device=device)
    emb = lightops.ops.embedding(ids, emb_w)
    assert emb.shape == (3, 64)

    lin_w = torch.randn((32, 64), dtype=torch.bfloat16, device=device)
    out = lightops.ops.bf16_gemm(emb, lin_w)
    assert out.shape == (3, 32)


def test_fusion_rules_longest_match_order() -> None:
    decode_rules = lightops.ops.list_fusion_rules(phase="decode")
    assert decode_rules[0].target == "mega_fp8_moe_ep"
    assert len(decode_rules[0].pattern) == 5

    prefill_targets = [r.target for r in lightops.ops.list_fusion_rules(phase="prefill")]
    assert "mega_fp8_moe_ep" not in prefill_targets
    assert "mhc4_pre_norm_fp8_quant" in prefill_targets


def test_mhc4_pre_and_post_reference() -> None:
    torch.manual_seed(0)
    m, h = 4, 256
    res = torch.randn(m, 4, h, dtype=torch.bfloat16)
    branch = torch.randn(m, h, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 4 * h, dtype=torch.bfloat16) * 0.02
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32) * 0.1
    norm_w = torch.randn(h, dtype=torch.bfloat16)

    y_bf16, post_mix, comb_mix, y_fp8, y_scale = lightops.ops.mhc4_pre_norm_fp8_quant(
        res, hc_fn, hc_scale, hc_base, norm_w, backend="reference"
    )
    assert y_bf16.shape == (m, h) and y_bf16.dtype == torch.bfloat16
    assert post_mix.shape == (m, 4)
    assert comb_mix.shape == (m, 4, 4)
    # Doubly-stochastic Sinkhorn property: row & col sums close to 1.0
    assert torch.allclose(comb_mix.sum(dim=-1), torch.ones(m, 4), atol=1e-3)
    assert torch.allclose(comb_mix.sum(dim=-2), torch.ones(m, 4), atol=1e-3)
    assert y_fp8 is not None and y_fp8.shape == (m, h) and y_fp8.dtype == torch.float8_e4m3fn
    assert y_scale is not None and y_scale.shape == (m, h // 128)

    out_res = lightops.ops.mhc4_post_expand(res, branch, post_mix, comb_mix, backend="reference")
    assert out_res.shape == (m, 4, h) and out_res.dtype == torch.bfloat16


def test_fp8_block_gemm_reference() -> None:
    torch.manual_seed(0)
    m, n, k = 8, 256, 256
    a_f = torch.randn(m, k, dtype=torch.bfloat16)
    b_f = torch.randn(n, k, dtype=torch.bfloat16)
    a_g = a_f.float().view(m, k // 128, 128)
    a_s = a_g.abs().amax(dim=-1).clamp(min=1e-12) / 448.0
    a = (a_g / a_s.unsqueeze(-1)).clamp(-448.0, 448.0).view(m, k).to(torch.float8_e4m3fn)

    b_g = b_f.float().view(n // 128, 128, k // 128, 128)
    b_s = b_g.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    b = (b_g / b_s.unsqueeze(1).unsqueeze(-1)).clamp(-448.0, 448.0).view(n, k).to(torch.float8_e4m3fn)

    y = lightops.ops.fp8_block_gemm(a, a_s, b, b_s, backend="reference")
    assert y.shape == (m, n) and y.dtype == torch.bfloat16
    y_ideal = (a_f.float() @ b_f.float().t()).to(torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(y.float().flatten(), y_ideal.float().flatten(), dim=0).item()
    assert cos > 0.998


def test_fp8_grouped_gemm_contiguous_and_masked_reference() -> None:
    torch.manual_seed(1)
    g, n, k = 4, 128, 128
    b = torch.randn(g, n, k, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    b_s = torch.ones(g, n // 128, k // 128, dtype=torch.float32) * 0.05

    # Contiguous: 2 blocks of 128 rows -> expert 1 and expert 3
    m_total = 256
    a_c = torch.randn(m_total, k, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    a_sc = torch.ones(m_total, k // 128, dtype=torch.float32) * 0.05
    m_indices = torch.cat([torch.full((128,), 1, dtype=torch.int32), torch.full((128,), 3, dtype=torch.int32)])
    y_c = lightops.ops.fp8_grouped_gemm_contiguous(a_c, a_sc, b, b_s, m_indices, backend="reference")
    assert y_c.shape == (m_total, n) and y_c.dtype == torch.bfloat16

    # Masked: 4 experts, only expert 0 (2 rows) and expert 2 (3 rows) active
    a_m = torch.randn(g, 16, k, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    a_sm = torch.ones(g, 16, k // 128, dtype=torch.float32) * 0.05
    masked_m = torch.tensor([2, 0, 3, 0], dtype=torch.int32)
    y_m = lightops.ops.fp8_grouped_gemm_masked(a_m, a_sm, b, b_s, masked_m, backend="reference")
    assert y_m.shape == (g, 16, n) and y_m.dtype == torch.bfloat16
    assert (y_m[1] == 0).all() and (y_m[3] == 0).all()


def test_kda_decode_conv1d_and_prefill_reference() -> None:
    torch.manual_seed(2)
    b, h, d = 2, 4, 16
    # 1. causal_conv1d_update
    x = torch.randn(b, h * d, dtype=torch.bfloat16)
    conv_st = torch.randn(4, h * d, 4, dtype=torch.bfloat16)
    conv_w = torch.randn(h * d, 1, 4, dtype=torch.bfloat16)
    idx = torch.tensor([0, 2], dtype=torch.int32)
    y_conv = lightops.ops.causal_conv1d_update(x, conv_st, conv_w, idx, backend="reference")
    assert y_conv.shape == (b, h * d) and y_conv.dtype == torch.bfloat16

    # 2. kda_recurrent_decode & kda_chunk_prefill equivalence
    t_len = 8
    q = torch.randn(t_len, h, d, dtype=torch.bfloat16)
    k = torch.randn(t_len, h, d, dtype=torch.bfloat16)
    v = torch.randn(t_len, h, d, dtype=torch.bfloat16)
    a = torch.randn(t_len, h, d, dtype=torch.bfloat16)
    bg = torch.randn(t_len, h, dtype=torch.bfloat16)
    A_log = torch.randn(h, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(h * d, dtype=torch.float32) * 0.1
    st_prefill = torch.zeros(2, h, d, d, dtype=torch.float32)
    st_step = torch.zeros(2, h, d, d, dtype=torch.float32)

    y_pre = lightops.ops.kda_chunk_prefill(q, k, v, a, bg, A_log, dt_bias, st_prefill, 0, safe_gate=True, backend="reference")
    idx0 = torch.tensor([0], dtype=torch.int32)
    ys = [
        lightops.ops.kda_recurrent_decode(q[t : t + 1], k[t : t + 1], v[t : t + 1], a[t : t + 1], bg[t : t + 1], A_log, dt_bias, st_step, idx0, safe_gate=True, backend="reference")
        for t in range(t_len)
    ]
    y_seq = torch.cat(ys, dim=0)
    assert torch.allclose(y_pre.float(), y_seq.float(), atol=1e-5)
    assert torch.allclose(st_prefill[0], st_step[0], atol=1e-5)


def test_dsa_indexer_and_sparse_mla_reference() -> None:
    torch.manual_seed(3)
    b, h_idx, d_idx, page_size = 2, 32, 128, 64
    num_pages, max_pages, topk = 16, 4, 32
    q_idx = torch.randn(b, h_idx, d_idx, dtype=torch.bfloat16)
    k_cache = torch.randn(num_pages, page_size, d_idx, dtype=torch.bfloat16)
    weights = torch.randn(b, h_idx, dtype=torch.float32) * (h_idx ** -0.5)
    block_table = torch.arange(b * max_pages, dtype=torch.int32).view(b, max_pages)
    seq_lens = torch.tensor([128, 96], dtype=torch.int32)

    slots = lightops.ops.dsa_indexer_topk(
        q_idx, k_cache, weights, block_table, seq_lens, topk=topk, backend="reference"
    )
    assert slots.shape == (b, topk) and slots.dtype == torch.int32
    assert (slots >= 0).all()

    h_mla, d_mla = 4, 512
    kv_mla = torch.randn(num_pages * page_size, d_mla, dtype=torch.bfloat16) * 0.1
    q_abs = torch.randn(b, h_mla, d_mla, dtype=torch.bfloat16) * 0.1
    out_dec = lightops.ops.dsa_sparse_mla_decode(q_abs, kv_mla, slots, backend="reference")
    out_pre = lightops.ops.dsa_sparse_mla_prefill(q_abs, kv_mla, slots, backend="reference")
    assert out_dec.shape == (b, h_mla, d_mla) and out_dec.dtype == torch.bfloat16
    assert torch.equal(out_dec, out_pre)


def test_moe_topk_route_reference() -> None:
    torch.manual_seed(4)
    m, e, topk = 6, 288, 8
    logits = torch.randn(m, e, dtype=torch.bfloat16)
    bias = torch.randn(e, dtype=torch.float32) * 0.1
    w, ids = lightops.ops.moe_topk_route(
        logits, bias=bias, topk=topk, routed_scaling_factor=2.5, backend="reference"
    )
    assert w.shape == (m, topk) and w.dtype == torch.float32
    assert ids.shape == (m, topk) and ids.dtype == torch.int32
    assert torch.allclose(w.sum(dim=-1), torch.full((m,), 2.5), atol=1e-5)
