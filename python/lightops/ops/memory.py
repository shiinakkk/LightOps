"""Paged KV & Host DRAM HiCache / HiSparse coalesced async DMA transfer interfaces."""

from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(name="hicache_dma_transfer", domain="memory", supported_dtypes=("fp8_e4m3", "bf16"))
)
