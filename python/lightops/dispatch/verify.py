from __future__ import annotations

import os
from typing import Any

import torch


def is_shadow_verify_enabled() -> bool:
    return os.environ.get("LIGHTOPS_VERIFY_REF", "0") == "1"


def _flatten_tensors(obj: Any) -> list[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, (tuple, list)):
        out: list[torch.Tensor] = []
        for item in obj:
            out.extend(_flatten_tensors(item))
        return out
    return []


def verify_against_reference(
    op_name: str,
    backend: str,
    actual: Any,
    expected: Any,
    rtol: float = 1e-2,
    atol: float = 1e-2,
) -> None:
    act_tensors = _flatten_tensors(actual)
    exp_tensors = _flatten_tensors(expected)
    if len(act_tensors) != len(exp_tensors):
        raise AssertionError(
            f"[ShadowVerify:{op_name}/{backend}] output count mismatch: "
            f"{len(act_tensors)} vs {len(exp_tensors)}"
        )
    for idx, (a, e) in enumerate(zip(act_tensors, exp_tensors)):
        a_f = a.detach().float()
        e_f = e.detach().float()
        if not torch.allclose(a_f, e_f, rtol=rtol, atol=atol):
            max_diff = (a_f - e_f).abs().max().item()
            raise AssertionError(
                f"[ShadowVerify:{op_name}/{backend}] output[{idx}] mismatch: "
                f"max_abs_diff={max_diff:.6f} (rtol={rtol}, atol={atol})"
            )
