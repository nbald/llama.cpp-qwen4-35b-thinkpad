#include "llama-ple-cache.h"
#include "llama.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void test_type_parity(ggml_type type, const char * tag) {
    const int64_t n_embd = 128; // matches Qwen4 ple_head_dim
    const int64_t n_rows = 4096;
    const uint64_t base_offset = 4096 + 64; // non-page-aligned offset to test pread arithmetic
    const size_t row_bytes = ggml_row_size(type, n_embd);

    std::mt19937 rng(12345u + (uint32_t) type);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> src_f32((size_t) n_rows * (size_t) n_embd);
    for (float & v : src_f32) {
        v = dist(rng);
    }

    std::vector<uint8_t> raw_table((size_t) n_rows * row_bytes);
    if (type == GGML_TYPE_F32) {
        std::memcpy(raw_table.data(), src_f32.data(), raw_table.size());
    } else {
        const auto * traits = ggml_get_type_traits(type);
        GGML_ASSERT(traits && traits->from_float_ref && traits->to_float);
        for (int64_t r = 0; r < n_rows; ++r) {
            traits->from_float_ref(src_f32.data() + (size_t) r * n_embd,
                                   raw_table.data() + (size_t) r * row_bytes,
                                   n_embd);
        }
    }

    // Write dummy header + raw quantized table to temporary file
    const std::string fname = std::string("/tmp/test_ple_row_cache_") + tag + ".bin";
    {
        FILE * f = std::fopen(fname.c_str(), "wb");
        GGML_ASSERT(f != nullptr);
        std::vector<uint8_t> hdr((size_t) base_offset, 0xA5);
        GGML_ASSERT(std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size());
        GGML_ASSERT(std::fwrite(raw_table.data(), 1, raw_table.size(), f) == raw_table.size());
        std::fclose(f);
    }

    // Compute reference dequantized rows directly (matching stock ggml_get_rows)
    auto ref_dequant = [&](int32_t row_id, float * out) {
        const uint8_t * src = raw_table.data() + (size_t) row_id * row_bytes;
        if (type == GGML_TYPE_F32) {
            std::memcpy(out, src, row_bytes);
        } else {
            ggml_get_type_traits(type)->to_float(src, out, n_embd);
        }
    };

    // Tiny cache budget (64 KiB) to force frequent evictions while checking bit-exactness
    {
        const size_t budget = 64u * 1024u;
        llama_ple_row_cache cache(fname, base_offset, type, n_embd, n_rows, budget);
        const auto s0 = cache.get_stats();
        GGML_ASSERT(s0.memory_bytes <= budget + 8192u);
        GGML_ASSERT(s0.capacity_rows > 0 && s0.capacity_rows < (size_t) n_rows);

        // Batch 1: random lookup with duplicates + out-of-order indices
        std::vector<int32_t> batch1;
        batch1.reserve(512);
        std::uniform_int_distribution<int32_t> row_dist(0, (int32_t) n_rows - 1);
        for (int i = 0; i < 400; ++i) {
            batch1.push_back(row_dist(rng));
        }
        // Inject explicit duplicates at end of batch
        for (int i = 0; i < 112; ++i) {
            batch1.push_back(batch1[i % 32]);
        }

        std::vector<float> got(batch1.size() * (size_t) n_embd, 0.0f);
        std::vector<float> ref(batch1.size() * (size_t) n_embd, 0.0f);
        cache.gather_f32(batch1.data(), batch1.size(), got.data());
        for (size_t i = 0; i < batch1.size(); ++i) {
            ref_dequant(batch1[i], ref.data() + i * (size_t) n_embd);
        }
        GGML_ASSERT(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);

        const auto s1 = cache.get_stats();
        GGML_ASSERT(s1.misses > 0);
        GGML_ASSERT(s1.hits >= 112); // duplicates in same batch served without extra pread

        // Batch 2: hot working set of 64 rows repeated twice -> second pass must be 100% cache hits
        std::vector<int32_t> hot(64);
        for (int i = 0; i < 64; ++i) {
            hot[i] = i * 17;
        }
        std::vector<float> hot_got(hot.size() * (size_t) n_embd);
        std::vector<float> hot_ref(hot.size() * (size_t) n_embd);
        for (size_t i = 0; i < hot.size(); ++i) {
            ref_dequant(hot[i], hot_ref.data() + i * (size_t) n_embd);
        }
        cache.gather_f32(hot.data(), hot.size(), hot_got.data());
        GGML_ASSERT(std::memcmp(hot_got.data(), hot_ref.data(), hot_got.size() * sizeof(float)) == 0);

        const auto s_before = cache.get_stats();
        cache.gather_f32(hot.data(), hot.size(), hot_got.data());
        const auto s_after = cache.get_stats();
        GGML_ASSERT(std::memcmp(hot_got.data(), hot_ref.data(), hot_got.size() * sizeof(float)) == 0);
        // Almost all or all hot rows should hit when capacity >> 64 (except if F32 tiny 64 KiB budget has ~16 sets)
        if (s_before.capacity_rows >= 256) {
            GGML_ASSERT(s_after.misses == s_before.misses);
            GGML_ASSERT(s_after.hits == s_before.hits + hot.size());
        }

        // Batch 3: full scan over all 4096 rows -> guarantees evictions and checks bit-exactness across entire table
        std::vector<int32_t> all_ids((size_t) n_rows);
        for (int64_t r = 0; r < n_rows; ++r) {
            all_ids[(size_t) r] = (int32_t) ((r * 2654435761ULL) % (uint64_t) n_rows);
        }
        std::vector<float> all_got((size_t) n_rows * (size_t) n_embd);
        std::vector<float> all_ref((size_t) n_rows * (size_t) n_embd);
        cache.gather_f32(all_ids.data(), all_ids.size(), all_got.data());
        for (size_t i = 0; i < all_ids.size(); ++i) {
            ref_dequant(all_ids[i], all_ref.data() + i * (size_t) n_embd);
        }
        GGML_ASSERT(std::memcmp(all_got.data(), all_ref.data(), all_got.size() * sizeof(float)) == 0);

        const auto s_end = cache.get_stats();
        GGML_ASSERT(s_end.evictions > 0);
    }

    std::remove(fname.c_str());
    std::printf("  [OK] %s: bit-exact parity + LRU eviction verified\n", tag);
}

int main() {
    llama_backend_init();
    test_type_parity(GGML_TYPE_IQ4_NL, "IQ4_NL");
    test_type_parity(GGML_TYPE_Q4_0,   "Q4_0");
    test_type_parity(GGML_TYPE_Q8_0,   "Q8_0");
    test_type_parity(GGML_TYPE_F32,    "F32");
    llama_backend_free();
    std::printf("test-ple-row-cache: ALL PASSED\n");
    return 0;
}
