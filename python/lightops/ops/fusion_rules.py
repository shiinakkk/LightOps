"""Centralized Fusion Rules Registry owned by LightOps (Single Source of Truth).

LightInfer's FusionPass queries `list_fusion_rules()` to automatically match multi-node
subgraphs (from 2-op elementwise fusions up to 5-op Mega-MoE EP kernels) using
longest-match-first priority, while honoring user overrides (disable/only/no_fuse/force).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

CanFuseFn = Callable[[list[Any], Any], bool]


@dataclass(frozen=True)
class FusionRule:
    target: str
    pattern: tuple[str, ...]
    phases: tuple[str, ...] = ("prefill", "decode", "verify")
    priority: int = 50
    enabled: bool = True
    can_fuse: CanFuseFn | None = None
    preserve_intermediate_outputs: bool = False
    description: str = ""


_FUSION_RULES: list[FusionRule] = []


def register_fusion_rule(rule: FusionRule) -> FusionRule:
    # Replace existing rule with same target+pattern if re-registered
    for idx, existing in enumerate(_FUSION_RULES):
        if existing.target == rule.target and existing.pattern == rule.pattern:
            _FUSION_RULES[idx] = rule
            return rule
    _FUSION_RULES.append(rule)
    return rule


def list_fusion_rules(*, phase: str | None = None, enabled_only: bool = True) -> list[FusionRule]:
    """Return fusion rules sorted by (len(pattern) DESC, priority DESC) for longest-match-first."""
    rules = [
        r
        for r in _FUSION_RULES
        if (not enabled_only or r.enabled) and (phase is None or phase in r.phases)
    ]
    rules.sort(key=lambda r: (len(r.pattern), r.priority), reverse=True)
    return rules


def get_fusion_rule(target: str) -> FusionRule:
    for r in _FUSION_RULES:
        if r.target == target:
            return r
    raise KeyError(f"FusionRule for target '{target}' is not registered in LightOps")


# ---------------------------------------------------------------------------
# Built-in LightOps Fusion Rules (GLM-5.3-Flash & general SM103 LLM patterns)
# ---------------------------------------------------------------------------

register_fusion_rule(
    FusionRule(
        target="mega_fp8_moe_ep",
        pattern=(
            "ep_dispatch",
            "fp8_grouped_gemm_masked",
            "silu_and_mul_fp8_quant",
            "fp8_grouped_gemm_masked",
            "ep_combine",
        ),
        phases=("decode", "verify"),
        priority=100,
        can_fuse=lambda nodes, cfg: getattr(cfg.parallel, "ep_size", 1) > 1,
        description="5-op persistent Mega-MoE fusing DeepEP dispatch/combine + DeepGEMM + SwiGLU+FP8",
    )
)

register_fusion_rule(
    FusionRule(
        target="mhc4_post_pre_norm_fp8_quant",
        pattern=("mhc4_post_expand", "mhc4_pre_norm_fp8_quant"),
        phases=("prefill", "decode", "verify"),
        priority=75,
        preserve_intermediate_outputs=True,
        description="Cross-sublayer fuse mHC4 post-expand + next sublayer mHC4 pre + RMSNorm + FP8 quant",
    )
)

register_fusion_rule(
    FusionRule(
        target="moe_fp8_w2_combine",
        pattern=("fp8_grouped_gemm_masked", "moe_masked_combine"),
        phases=("decode", "verify"),
        priority=72,
        description="Output-stationary fuse MoE W2 masked FP8 GEMM + weighted combine (+ optional shared residual)",
    )
)

register_fusion_rule(
    FusionRule(
        target="mhc4_pre_norm_fp8_quant",
        pattern=("mhc4_pre", "rms_norm", "fp8_dynamic_quant"),
        phases=("prefill", "decode", "verify"),
        priority=70,
        description="Fuse 4-stream mHC pre-combine + RMSNorm + 1x128 FP8 quant",
    )
)

register_fusion_rule(
    FusionRule(
        target="mhc4_pre_norm_fp8_quant",
        pattern=("mhc4_pre", "rms_norm"),
        phases=("prefill", "decode", "verify"),
        priority=65,
        description="Fuse 4-stream mHC pre-combine + RMSNorm (TileLang mhc_pre_big_fuse_with_norm)",
    )
)

register_fusion_rule(
    FusionRule(
        target="silu_and_mul_fp8_quant",
        pattern=("silu_and_mul", "fp8_dynamic_quant"),
        phases=("prefill", "decode", "verify"),
        priority=60,
        description="Fuse SwiGLU (with optional swiglu_limit) + 1x128 FP8 E4M3 quant",
    )
)

register_fusion_rule(
    FusionRule(
        target="fused_rms_norm_fp8_quant",
        pattern=("rms_norm", "fp8_dynamic_quant"),
        phases=("prefill", "decode", "verify"),
        priority=58,
        preserve_intermediate_outputs=True,
        description="Fuse RMSNorm + 1x128 FP8 E4M3 dynamic quant",
    )
)

register_fusion_rule(
    FusionRule(
        target="indexer_rope_write_paged_kv",
        pattern=("rope", "write_paged_kv"),
        phases=("prefill", "decode", "verify"),
        priority=55,
        description="Fuse interleaved RoPE + paged FP8 KV / Indexer key cache write",
    )
)
