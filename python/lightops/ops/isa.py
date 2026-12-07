"""LightOps Operator ISA Metadata Registry.

Exposes structured operator capabilities (shape inference, supported dtypes, fusion patterns,
and stateless graph-safety guarantees) so the LightInfer Macro-IR compiler can perform
data-driven operator selection, automatic fusion, and 0-GPU static shape verification
without hardcoding kernel lists.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

ShapeInferFn = Callable[..., tuple[tuple[int | str, ...], ...]]


@dataclass(frozen=True)
class OpISASpec:
    name: str
    domain: str
    supported_dtypes: tuple[str, ...]
    phases: tuple[str, ...] = ("prefill", "decode", "verify")
    graph_safe: bool = True
    # Optional fusion signature: sequence of semantic op tags this fused kernel replaces
    fuses_from: tuple[str, ...] = ()
    # Optional symbolic shape inference function for 0-GPU static verification
    shape_infer: ShapeInferFn | None = None


_ISA_REGISTRY: dict[str, OpISASpec] = {}
_PHASE_VARIANTS: dict[str, dict[str, str]] = {}


def register_isa(spec: OpISASpec) -> OpISASpec:
    _ISA_REGISTRY[spec.name] = spec
    return spec


def register_phase_variants(semantic_op: str, variants: dict[str, str]) -> None:
    """Register phase-specific LightOps ISA targets for a phase-polymorphic semantic op."""
    _PHASE_VARIANTS[semantic_op] = dict(variants)


def resolve_phase_variant(semantic_op: str, phase: str) -> str | None:
    """Resolve a phase-polymorphic semantic op (e.g. 'kda_core') to its concrete ISA op."""
    variants = _PHASE_VARIANTS.get(semantic_op)
    if variants is None:
        return None
    return variants.get(phase, variants.get("default"))


def list_phase_variants() -> dict[str, dict[str, str]]:
    return {k: dict(v) for k, v in _PHASE_VARIANTS.items()}


def get_isa(op_name: str) -> OpISASpec:
    if op_name not in _ISA_REGISTRY:
        raise KeyError(f"Op '{op_name}' is not registered in LightOps ISA")
    return _ISA_REGISTRY[op_name]


def list_isa() -> dict[str, OpISASpec]:
    return dict(_ISA_REGISTRY)


def find_fused_op(pattern: tuple[str, ...]) -> OpISASpec | None:
    """Lookup a fused LightOps ISA op that replaces the exact semantic pattern."""
    for spec in _ISA_REGISTRY.values():
        if spec.fuses_from and spec.fuses_from == pattern:
            return spec
    return None
