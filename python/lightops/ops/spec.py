"""Speculative decoding (MTP 5-step verify/accept) & vocabulary sampling interfaces."""

from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(name="mtp_verify_accept", domain="spec", supported_dtypes=("bf16", "fp32"), phases=("verify",))
)
register_isa(
    OpISASpec(name="sample_tokens", domain="spec", supported_dtypes=("bf16", "fp32"), phases=("decode", "verify"))
)
