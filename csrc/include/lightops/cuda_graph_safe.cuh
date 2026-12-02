#pragma once

#include <cstdint>

namespace lightops {

// Device-side descriptor passed by value or device pointer so kernels never need host sync.
struct GraphSafeStepMeta {
    const int32_t* num_active_tokens;   // device scalar [1]
    const int32_t* req_to_slot;         // device array [max_bs]
    const int32_t* seq_lens;            // device array [max_bs]
    int32_t max_batch_size;
};

__host__ __device__ __forceinline__ int64_t align_up(int64_t n, int64_t align) {
    return (n + align - 1) / align * align;
}

}  // namespace lightops
