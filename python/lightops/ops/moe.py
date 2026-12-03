"""MoE routing, permutation, and unpermutation interfaces (288 routed + 1 shared, top-8)."""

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
