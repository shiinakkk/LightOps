"""DSA (DeepSeek Sparse Attention / KPool-DSA + MLA) operator interfaces (11/45 layers)."""

from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(name="dsa_indexer_topk", domain="dsa", supported_dtypes=("bf16", "fp8_e4m3"))
)
register_isa(
    OpISASpec(name="dsa_sparse_mla_prefill", domain="dsa", supported_dtypes=("fp8_e4m3", "bf16"), phases=("prefill",))
)
register_isa(
    OpISASpec(name="dsa_sparse_mla_decode", domain="dsa", supported_dtypes=("fp8_e4m3", "bf16"), phases=("decode", "verify"))
)
register_isa(
    OpISASpec(
        name="indexer_rope_write_paged_kv",
        domain="dsa",
        supported_dtypes=("bf16", "fp8_e4m3"),
        fuses_from=("rope", "write_paged_kv"),
    )
)
