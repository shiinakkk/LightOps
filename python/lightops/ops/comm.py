"""Low-latency NVLink TP=4 / EP collective communication interfaces."""

from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(name="tp_allreduce", domain="comm", supported_dtypes=("bf16", "fp16", "fp32"))
)
register_isa(
    OpISASpec(name="ep_dispatch", domain="comm", supported_dtypes=("bf16", "fp8_e4m3"))
)
register_isa(
    OpISASpec(name="ep_combine", domain="comm", supported_dtypes=("bf16", "fp32"))
)
