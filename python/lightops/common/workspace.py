from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass
class Workspace:
    """Pre-allocated scratch buffer passed into operators to guarantee zero dynamic malloc
    inside CUDA Graph capture/replay."""

    buffer: torch.Tensor
    offset: int = 0

    @classmethod
    def allocate(cls, size_bytes: int, device: torch.device | str = "cuda") -> Workspace:
        buf = torch.empty((size_bytes,), dtype=torch.uint8, device=device)
        return cls(buffer=buf, offset=0)

    @property
    def capacity_bytes(self) -> int:
        return self.buffer.numel()

    def reset(self) -> None:
        self.offset = 0

    @contextmanager
    def scoped(self) -> Iterator[Workspace]:
        """Reclaim temporary scratch space after a single stream-ordered kernel completes."""
        saved = self.offset
        try:
            yield self
        finally:
            self.offset = saved

    def slice(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        align: int = 256,
    ) -> torch.Tensor:
        aligned_off = (self.offset + align - 1) // align * align
        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = numel * torch.empty((), dtype=dtype).element_size()
        end = aligned_off + nbytes
        if end > self.capacity_bytes:
            # Strict zero-malloc inside CUDA Graph capture; allow eager prefill fallback for long seqs
            if self.buffer.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Workspace overflow during CUDA Graph capture: requested {end} bytes, "
                    f"capacity {self.capacity_bytes} bytes"
                )
            return torch.empty(shape, dtype=dtype, device=self.buffer.device)
        raw = self.buffer[aligned_off:end]
        self.offset = end
        return raw.view(dtype).view(shape)
