from __future__ import annotations

import types
from pathlib import Path
from unittest import mock

import pytest
import torch

import lightops
from lightops.dispatch.hot_reload import (
    list_hot_kernels,
    reload_kernel_fn,
    reload_kernel_from_cu,
    reload_kernel_from_file,
    restore_all_kernels,
    restore_kernel,
)


@pytest.fixture(autouse=True)
def _clean_hot_kernels():
    yield
    restore_all_kernels()


def test_hot_reload_decorator_file_v1_v2_and_restore(tmp_path: Path):
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    w = torch.ones(16, dtype=torch.bfloat16)
    baseline = lightops.ops.rms_norm(x, w, eps=1e-6)

    kfile = tmp_path / "custom_rms.py"
    kfile.write_text(
        """
import torch
from lightops.dispatch.registry import register_kernel

@register_kernel(
    op="rms_norm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=99,
)
def rms_norm_v1(x, weight, eps=1e-6, out=None):
    xf = x.float()
    res = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float() * 2.0).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
""",
        encoding="utf-8",
    )

    recs_v1 = reload_kernel_from_file(kfile)
    assert len(recs_v1) == 1
    assert recs_v1[0].op == "rms_norm"
    assert recs_v1[0].backend == "reference"
    assert ("rms_norm", "reference") in list_hot_kernels()

    out_v1 = lightops.ops.rms_norm(x, w, eps=1e-6)
    assert torch.allclose(out_v1.float(), baseline.float() * 2.0, atol=2e-2, rtol=2e-2)

    # Modify the same file in-place to v2 and hot-reload again
    kfile.write_text(
        """
import torch
from lightops.dispatch.registry import register_kernel

@register_kernel(
    op="rms_norm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=99,
)
def rms_norm_v2(x, weight, eps=1e-6, out=None):
    xf = x.float()
    res = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float() * 3.0).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
""",
        encoding="utf-8",
    )

    recs_v2 = reload_kernel_from_file(kfile)
    assert recs_v2[0].generation > recs_v1[0].generation
    out_v2 = lightops.ops.rms_norm(x, w, eps=1e-6)
    assert torch.allclose(out_v2.float(), baseline.float() * 3.0, atol=3e-2, rtol=2e-2)

    # Restore exact baseline
    restored = restore_kernel("rms_norm")
    assert restored == [("rms_norm", "reference")]
    assert list_hot_kernels() == {}
    out_restored = lightops.ops.rms_norm(x, w, eps=1e-6)
    assert torch.equal(out_restored, baseline)


def test_hot_reload_plain_function_file_and_in_memory(tmp_path: Path):
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    w = torch.ones(16, dtype=torch.bfloat16)
    baseline = lightops.ops.rms_norm(x, w, eps=1e-6)

    kfile = tmp_path / "plain_rms.py"
    kfile.write_text(
        """
def my_fast_rms(x, weight, eps=1e-6, out=None):
    return x * 0.0
""",
        encoding="utf-8",
    )

    recs = reload_kernel_from_file(kfile, op="rms_norm", fn_name="my_fast_rms")
    assert len(recs) == 1
    assert torch.equal(lightops.ops.rms_norm(x, w), torch.zeros_like(x))

    # In-memory callable override
    rec_mem = reload_kernel_fn("rms_norm", lambda x, weight, eps=1e-6, out=None: torch.ones_like(x))
    assert rec_mem.op == "rms_norm"
    assert torch.equal(lightops.ops.rms_norm(x, w), torch.ones_like(x))

    restore_all_kernels()
    assert torch.equal(lightops.ops.rms_norm(x, w, eps=1e-6), baseline)


def test_hot_reload_atomic_staging_prevents_partial_mutation(tmp_path: Path):
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    w = torch.ones(16, dtype=torch.bfloat16)
    baseline = lightops.ops.rms_norm(x, w, eps=1e-6)

    broken = tmp_path / "broken_partial.py"
    broken.write_text(
        """
from lightops.dispatch.registry import register_kernel

@register_kernel(op="rms_norm", backend="reference", arches=("any",), dtypes=("any",), phases=("prefill", "decode", "verify"))
def should_never_commit(x, weight, eps=1e-6):
    return x * 999.0

raise RuntimeError("boom after decorator")
""",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="boom after decorator"):
        reload_kernel_from_file(broken)

    assert list_hot_kernels() == {}
    assert torch.equal(lightops.ops.rms_norm(x, w, eps=1e-6), baseline)


def test_hot_reload_from_cu_versioned_build_and_rank_isolation(tmp_path: Path):
    cu_file = tmp_path / "my_rms.cu"
    cu_file.write_text("// stub cu kernel\n", encoding="utf-8")

    fake_ext_v1 = types.SimpleNamespace(rms_norm_hot=lambda x, w, eps=1e-6, out=None: x * 4.0)
    fake_ext_v2 = types.SimpleNamespace(rms_norm_hot=lambda x, w, eps=1e-6, out=None: x * 5.0)
    calls: list[dict] = []

    def _fake_load(**kwargs):
        calls.append(kwargs)
        return fake_ext_v1 if len(calls) == 1 else fake_ext_v2

    with mock.patch("torch.utils.cpp_extension.load", side_effect=_fake_load):
        rec1 = reload_kernel_from_cu(
            cu_file,
            op="rms_norm",
            fn_name="rms_norm_hot",
            backend="reference",
            rank=2,
            build_dir=tmp_path / "build",
        )
        rec2 = reload_kernel_from_cu(
            cu_file,
            op="rms_norm",
            fn_name="rms_norm_hot",
            backend="reference",
            rank=2,
            build_dir=tmp_path / "build",
        )

    assert len(calls) == 2
    assert calls[0]["name"] != calls[1]["name"]
    assert calls[0]["name"].startswith("_lightops_hot_rms_norm_v")
    assert "rank2" in calls[0]["build_directory"]
    assert rec2.generation > rec1.generation

    x = torch.ones(2, 8, dtype=torch.bfloat16)
    w = torch.ones(8, dtype=torch.bfloat16)
    out = lightops.ops.rms_norm(x, w)
    assert torch.allclose(out.float(), torch.full((2, 8), 5.0))

    restore_kernel("rms_norm")
    assert list_hot_kernels() == {}
