"""Low-latency NVLink TP=4 / EP collective communication interfaces."""

from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(name="tp_allreduce", domain="comm", supported_dtypes=("bf16", "fp16", "fp32"))
)
