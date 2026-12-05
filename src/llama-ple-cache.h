#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

// Bounded userspace 8-way set-associative LRU row cache for large PLE / n-gram
// embedding tables (e.g., Qwen4's 20B per_layer_token_embd.weight).
//
// Reads quantized rows on demand via pread() (or ReadFile on Windows) and
// dequantizes them with ggml's exact type traits, preventing OS mmap page-cache
// bloat on memory-constrained laptops while preserving bit-exact output parity
// with stock ggml_get_rows.
class llama_ple_row_cache {
public:
    struct stats {
        uint64_t hits          = 0;
        uint64_t misses        = 0;
        uint64_t evictions     = 0;
        uint64_t bytes_read    = 0;
        size_t   n_sets        = 0;
        size_t   capacity_rows = 0;
        size_t   memory_bytes  = 0;
    };

    llama_ple_row_cache(
            const std::string & path,
            uint64_t            base_offset,
            ggml_type           type,
            int64_t             n_embd,
            int64_t             n_rows,
            size_t              budget_bytes);

    ~llama_ple_row_cache();

    llama_ple_row_cache(const llama_ple_row_cache &) = delete;
    llama_ple_row_cache & operator=(const llama_ple_row_cache &) = delete;

    // Gather `count` rows indexed by `row_ids` and dequantize to F32 into `dst_f32`
    // (layout: count consecutive rows of `n_embd` floats, matching ggml_get_rows).
    void gather_f32(const int32_t * row_ids, size_t count, float * dst_f32);

    // Fetch raw quantized row bytes into `dst_raw` (size >= row_bytes).
    void fetch_raw_row(int32_t row_id, void * dst_raw);

    stats get_stats() const;

    ggml_type type() const { return type_; }
    int64_t   n_embd() const { return n_embd_; }
    int64_t   n_rows() const { return n_rows_; }
    size_t    row_bytes() const { return row_bytes_; }

private:
    static constexpr size_t WAYS = 8;

    struct cache_set {
        int64_t  row_ids[WAYS];
        uint32_t stamps[WAYS];
    };

    size_t set_index(int64_t row_id) const;
    uint32_t next_clock_locked();
    uint8_t * slot_ptr(size_t set_idx, size_t way);
    const uint8_t * slot_ptr(size_t set_idx, size_t way) const;
    void dequant_row(const uint8_t * src, float * dst) const;
    void pread_exact(void * dst, size_t len, uint64_t offset) const;
    void advise_dontneed_locked();

    std::string path_;
    uint64_t    base_offset_ = 0;
    ggml_type   type_        = GGML_TYPE_F32;
    int64_t     n_embd_      = 0;
    int64_t     n_rows_      = 0;
    size_t      row_bytes_   = 0;
    size_t      row_stride_  = 0;
    size_t      n_sets_      = 0;
    size_t      mem_bytes_   = 0;

    ggml_to_float_t to_float_fn_ = nullptr;

#if defined(_WIN32)
    void * file_handle_ = nullptr;
#else
    int fd_ = -1;
#endif

    mutable std::mutex     mtx_;
    uint32_t               clock_ = 1;
    std::vector<cache_set> sets_;
    std::vector<uint8_t>   data_;

    uint64_t stat_hits_             = 0;
    uint64_t stat_misses_           = 0;
    uint64_t stat_evictions_        = 0;
    uint64_t stat_bytes_read_       = 0;
    uint64_t misses_since_advise_   = 0;

    struct miss_item {
        int32_t row_id;
        size_t  out_idx;
    };
    std::vector<miss_item> miss_scratch_;
};
