#pragma once

#include <cstdint>

namespace lightops {

// Single source of truth for GLM-5.3-Flash memory layouts shared across CUDA / TileLang / Triton.

struct PagedMLAKVLayout {
    int32_t num_pages;
    int32_t page_size;       // tokens per page (e.g. 64)
    int32_t kv_lora_rank;    // latent dim
    int32_t qk_rope_dim;     // rope dim
    // FP8 E4M3 latent KV pool: [num_pages, page_size, kv_lora_rank + qk_rope_dim]
    // Scale pool (if per-token/block): [num_pages, page_size, num_scale_groups]
};

struct PagedIndexerKVLayout {
    int32_t num_pages;
    int32_t page_size;
    int32_t index_head_dim;
    // Indexer key cache pool: [num_pages, page_size, index_head_dim]
};

struct KDAStateLayout {
    int32_t num_slots;       // active request slots + prefix cache checkpoint slots
    int32_t num_heads;       // per TP rank
    int32_t head_k_dim;
    int32_t head_v_dim;
    // Recurrent state pool: [num_slots, num_heads, head_k_dim, head_v_dim]
};

struct ReplaySSMRingLayout {
    int32_t max_reqs;
    int32_t ring_capacity;   // e.g. max_draft_tokens + 1 (6)
    int32_t num_heads;
    int32_t head_dim;
    // Short ring buffer storing recent SSM inputs for zero-cost speculative rollback
};

}  // namespace lightops
