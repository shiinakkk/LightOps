from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from lightops.dispatch.registry import get_kernels


@pytest.fixture(autouse=True)
def _seed_everything() -> None:
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def available_backends_for(op_name: str) -> list[str]:
    return [name for name, entry in sorted(get_kernels(op_name).items()) if entry.is_available()]


def assert_cuda_graph_safe(fn: Callable[[], Any]) -> None:
    """Verify a kernel executes cleanly inside CUDA Graph capture & replay with zero host sync."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for CUDA Graph audit")
    # Warmup
    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
