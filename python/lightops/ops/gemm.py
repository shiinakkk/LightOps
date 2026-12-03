"""FP8 128x128 Block-Scaled Dense & Grouped GEMM interfaces (DeepGEMM SM100/SM103 lineage)."""

from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(
        name="fp8_block_gemm",
        domain="gemm",
        supported_dtypes=("fp8_e4m3",),
        shape_infer=lambda x_shape, w_shape: ((*x_shape[:-1], w_shape[0]),),
    )
)
register_isa(
    OpISASpec(
        name="fp8_grouped_gemm_contiguous",
        domain="gemm",
        supported_dtypes=("fp8_e4m3",),
        phases=("prefill",),
    )
)
register_isa(
    OpISASpec(
        name="fp8_grouped_gemm_masked",
        domain="gemm",
        supported_dtypes=("fp8_e4m3",),
        phases=("decode", "verify"),
    )
)
