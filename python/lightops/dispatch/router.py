from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import yaml

from lightops.common.arch import get_arch_info
from lightops.dispatch.registry import KernelEntry, get_hot_override, get_kernels
from lightops.dispatch.verify import is_shadow_verify_enabled, verify_against_reference

_CONFIG_DIR = Path(__file__).parent / "configs"


@functools.lru_cache(maxsize=4)
def _load_policy_config(sm_arch: str) -> dict[str, Any]:
    candidates = [
        _CONFIG_DIR / f"b300_{sm_arch}.yaml",
        _CONFIG_DIR / f"{sm_arch}.yaml",
        _CONFIG_DIR / "b300_sm103.yaml",
        _CONFIG_DIR / "b300_sm100.yaml",
    ]
    for path in candidates:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    return {}


def _select_from_policy(op: str, phase: str, num_tokens: int | None) -> str | None:
    policy = _load_policy_config(get_arch_info().sm_arch)
    op_cfg = policy.get("ops", {}).get(op)
    if not op_cfg:
        return None
    phase_cfg = op_cfg.get(phase, op_cfg.get("default"))
    if isinstance(phase_cfg, str):
        return phase_cfg
    if isinstance(phase_cfg, list) and num_tokens is not None:
        for rule in phase_cfg:
            min_t = rule.get("min_tokens", 0)
            max_t = rule.get("max_tokens", float("inf"))
            if min_t <= num_tokens <= max_t:
                return rule.get("backend")
    return op_cfg.get("fallback")


def resolve_backend(
    op: str,
    *,
    phase: str = "decode",
    dtype: str = "any",
    num_tokens: int | None = None,
    backend: str | None = None,
    require_graph_safe: bool = False,
) -> KernelEntry:
    kernels = get_kernels(op)
    if not kernels:
        raise KeyError(f"No kernels registered for op '{op}'")

    # 1. Explicit argument or environment variable override
    env_op_key = f"LIGHTOPS_BACKEND_{op.upper()}"
    forced = backend or os.environ.get(env_op_key) or os.environ.get("LIGHTOPS_FORCE_BACKEND")
    if forced:
        if forced not in kernels:
            raise ValueError(
                f"Requested backend '{forced}' for op '{op}' is not registered "
                f"(available: {sorted(kernels.keys())})"
            )
        entry = kernels[forced]
        if not entry.is_available():
            raise RuntimeError(
                f"Requested backend '{forced}' for op '{op}' is unavailable on "
                f"{get_arch_info().sm_arch}"
            )
        return entry

    def _eligible(entry: KernelEntry) -> bool:
        if not entry.is_available():
            return False
        if require_graph_safe and not entry.graph_safe:
            return False
        if phase not in entry.phases and "any" not in entry.phases:
            return False
        if dtype != "any" and "any" not in entry.dtypes and dtype not in entry.dtypes:
            return False
        return True

    # 2. Active hot-reloaded kernel override (takes precedence over static hardware policy,
    #    while still yielding to explicit `backend=` / env overrides such as reference diff)
    hot_entry = get_hot_override(op)
    if hot_entry is not None and _eligible(hot_entry):
        return hot_entry

    # 3. Hardware policy table lookup
    policy_backend = _select_from_policy(op, phase, num_tokens)
    if policy_backend and policy_backend in kernels and _eligible(kernels[policy_backend]):
        return kernels[policy_backend]

    # 4. Highest-priority eligible registered kernel
    eligible_entries = [e for e in kernels.values() if _eligible(e)]
    if not eligible_entries:
        raise RuntimeError(
            f"No eligible backend available for op '{op}' "
            f"(arch={get_arch_info().sm_arch}, phase={phase}, dtype={dtype})"
        )
    eligible_entries.sort(key=lambda e: e.priority, reverse=True)
    return eligible_entries[0]


def dispatch(
    op: str,
    *args: Any,
    phase: str = "decode",
    dtype: str = "any",
    num_tokens: int | None = None,
    backend: str | None = None,
    require_graph_safe: bool = False,
    **kwargs: Any,
) -> Any:
    entry = resolve_backend(
        op,
        phase=phase,
        dtype=dtype,
        num_tokens=num_tokens,
        backend=backend,
        require_graph_safe=require_graph_safe,
    )
    result = entry.fn(*args, **kwargs)

    if is_shadow_verify_enabled() and entry.backend != "reference":
        kernels = get_kernels(op)
        if "reference" in kernels:
            ref_result = kernels["reference"].fn(*args, **kwargs)
            verify_against_reference(op, entry.backend, result, ref_result)

    return result
