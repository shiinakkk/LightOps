from __future__ import annotations

import lightops
import pytest
import torch

from tests.conftest import available_backends_for


def _head_gemm_inputs(k: int, device: str) -> tuple[torch.Tensor, ...]:
    # Distinct heads and rectangular matrices expose swapped head / reduction axes.
    x = torch.randint(-4, 5, (3, 2, k), device=device).bfloat16()
    w = torch.randint(-4, 5, (2, 5, k), device=device).bfloat16()
    heads = [x[:, h].float() @ w[h].float().T for h in range(2)]
    return x, w, torch.stack(heads, dim=1).bfloat16()


def test_head_gemm_reference_and_cpu_default() -> None:
    x, w, expected = _head_gemm_inputs(7, "cpu")  # not a multiple of the CUDA vector width
    out = torch.full_like(expected, float("nan"))
    actual = lightops.ops.bf16_head_gemm_nt(x, w, out=out)
    assert actual is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    reference = lightops.ops.bf16_head_gemm_nt(x, w, backend="reference")
    torch.testing.assert_close(reference, expected, rtol=0, atol=0)


def _require_native(op: str) -> None:
    if "cuda" not in available_backends_for(op) or not hasattr(torch.ops._lightops_C, op):
        pytest.skip(f"LightOps CUDA kernel {op} is unavailable")


def test_head_gemm_native_cuda() -> None:
    _require_native("bf16_head_gemm_nt")
    x, w, expected = _head_gemm_inputs(16, "cuda")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        actual = lightops.ops.bf16_head_gemm_nt(x, w, phase="verify", backend="cuda")
    assert "_lightops_C::bf16_head_gemm_nt" in {event.key for event in trace.key_averages()}
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_pack_sf_rejects_cpu() -> None:
    with pytest.raises(RuntimeError, match="(?i)cuda"):
        lightops.ops.pack_sf_ue8m0(torch.ones((2, 5), dtype=torch.float32))


@pytest.mark.parametrize("weight_scale", [True, False], ids=["grouped-weights", "activations"])
def test_pack_sf_native_layout(weight_scale: bool) -> None:
    _require_native("pack_sf_ue8m0")
    scale = torch.tensor(
        [[1 / 16, 1 / 8, 1 / 4, 1 / 2, 1], [1, 1 / 2, 1 / 4, 1 / 8, 1 / 16]], device="cuda"
    )
    # The final group holds one exponent; unused bytes represent a scale of one.
    words = torch.tensor(
        [[0x7E7D7C7B, 0x7C7D7E7F], [0x7F7F7F7F, 0x7F7F7F7B]], dtype=torch.int32, device="cuda"
    )
    if weight_scale:
        scale = scale.view(2, 1, 5)
        expected = words.repeat_interleave(128, dim=1)
    else:
        expected = torch.full((2, 128), 0x7F7F7F7F, dtype=torch.int32, device="cuda")
        expected[:, :2] = words
    out = torch.empty_like(expected)
    actual = lightops.ops.pack_sf_ue8m0(scale, is_b_128x128=weight_scale, out=out, backend="cuda")
    assert actual is out
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
