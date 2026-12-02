# LightOps

Pure, self-contained, multi-backend (`CUDA` / `TileLang` / `Triton` + `Reference`) LLM inference operator library targeting **NVIDIA B300 (SM100, CUDA 13.0)** and **GLM-5.3-Flash (320B-A18B, FP8)**.

## Design Highlights
- **Pure Native Backends**: Zero runtime wrappers around third-party inference op libraries. External SOTA kernels are decomposed, common primitives are reused or sunk into `csrc/include/lightops/` and `python/lightops/primitives/`, and kernels are rewritten to our unified contract.
- **CUDA Graph First**: Explicit `Workspace` allocation, zero dynamic malloc, zero host sync on hot paths.
- **Unified Dispatcher & Shadow Verify**: Route by `(op, sm, dtype, phase, shape_bucket)` via `python/lightops/dispatch/configs/b300_sm100.yaml`, with `LIGHTOPS_BACKEND_<OP>=<backend>` overrides and `LIGHTOPS_VERIFY_REF=1` shadow verification.

## Quick Start
```bash
# Editable Python install
pip install -e ".[dev]"

# Selective CUDA build on B300 (SM100)
cmake -B build -G Ninja -DLIGHTOPS_CUDA_ARCHS="100a" -DLIGHTOPS_BUILD_MODULES="norm_residual"
cmake --build build -j

# Run unit tests (all registered backends vs reference)
pytest
```
