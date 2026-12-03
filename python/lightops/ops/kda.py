"""KDA (Kimi Delta Attention) & ReplaySSM operator interfaces (34/45 layers in GLM-5.3-Flash)."""

from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(name="kda_chunk_prefill", domain="kda", supported_dtypes=("bf16",), phases=("prefill",))
)
register_isa(
    OpISASpec(name="kda_recurrent_decode", domain="kda", supported_dtypes=("bf16",), phases=("decode",))
)
register_isa(
    OpISASpec(name="kda_replayssm_verify", domain="kda", supported_dtypes=("bf16",), phases=("verify",))
)
register_isa(
    OpISASpec(name="causal_conv1d_prefill", domain="kda", supported_dtypes=("bf16",), phases=("prefill",))
)
register_isa(
    OpISASpec(name="causal_conv1d_update", domain="kda", supported_dtypes=("bf16",), phases=("decode", "verify"))
)
