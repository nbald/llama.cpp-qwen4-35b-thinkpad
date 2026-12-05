#include "llama-ple-cache.h"
#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

llama_ple_row_cache::llama_ple_row_cache(
        const std::string & path,
        uint64_t            base_offset,
        ggml_type           type,
        int64_t             n_embd,
        int64_t             n_rows,
        size_t              budget_bytes) :
    path_(path),
    base_offset_(base_offset),
    type_(type),
    n_embd_(n_embd),
    n_rows_(n_rows) {
    if (n_embd_ <= 0 || n_rows_ <= 0) {
        throw std::runtime_error("llama_ple_row_cache: invalid table dimensions");
    }

    row_bytes_  = ggml_row_size(type_, n_embd_);
    row_stride_ = (row_bytes_ + 7u) & ~size_t(7u);

    if (type_ != GGML_TYPE_F32) {
        const auto * traits = ggml_get_type_traits(type_);
        if (!traits || !traits->to_float) {
            throw std::runtime_error(format("llama_ple_row_cache: unsupported ggml type %s", ggml_type_name(type_)));
        }
        to_float_fn_ = traits->to_float;
    }

    const size_t bytes_per_set = sizeof(cache_set) + WAYS * row_stride_;
    n_sets_    = std::max<size_t>(1, budget_bytes / bytes_per_set);
    mem_bytes_ = n_sets_ * bytes_per_set;

    sets_.resize(n_sets_);
    for (auto & s : sets_) {
        for (size_t w = 0; w < WAYS; ++w) {
            s.row_ids[w] = -1;
            s.stamps[w]  = 0;
        }
    }
    data_.resize(n_sets_ * WAYS * row_stride_);

#if defined(_WIN32)
    HANDLE h = CreateFileA(
            path_.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            NULL,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
            NULL);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(format("llama_ple_row_cache: failed to open '%s'", path_.c_str()));
    }
    file_handle_ = (void *) h;
#else
    fd_ = ::open(path_.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error(format("llama_ple_row_cache: failed to open '%s': %s", path_.c_str(), std::strerror(errno)));
    }
#ifdef __linux__
    // Disable kernel sequential readahead on random hash lookups
    (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
#endif

    LLAMA_LOG_INFO("%s: initialized 8-way LRU cache for '%s' (%s, %lldx%lld, row=%zu B): %zu sets x 8 = %zu rows (%.2f MiB)\n",
            __func__,
            path_.c_str(),
            ggml_type_name(type_),
            (long long) n_embd_,
            (long long) n_rows_,
            row_bytes_,
            n_sets_,
            n_sets_ * WAYS,
            (double) mem_bytes_ / (1024.0 * 1024.0));
}

llama_ple_row_cache::~llama_ple_row_cache() {
    if (stat_hits_ + stat_misses_ > 0) {
        const double hit_rate = 100.0 * (double) stat_hits_ / (double) (stat_hits_ + stat_misses_);
        LLAMA_LOG_INFO("%s: PLE cache stats: hits=%llu misses=%llu (hit_rate=%.2f%%) evictions=%llu read=%.2f MiB\n",
                __func__,
                (unsigned long long) stat_hits_,
                (unsigned long long) stat_misses_,
                hit_rate,
                (unsigned long long) stat_evictions_,
                (double) stat_bytes_read_ / (1024.0 * 1024.0));
    }
#if defined(_WIN32)
    if (file_handle_ != nullptr) {
        CloseHandle((HANDLE) file_handle_);
        file_handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

size_t llama_ple_row_cache::set_index(int64_t row_id) const {
    // SplitMix64 mixing + Lemire fastrange for uniform O(1) distribution without division
    uint64_t h = (uint64_t) row_id + 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    h ^= (h >> 31);
    return (size_t) (((uint64_t) (uint32_t) h * (uint64_t) n_sets_) >> 32);
}

uint32_t llama_ple_row_cache::next_clock_locked() {
    if (clock_ == std::numeric_limits<uint32_t>::max()) {
        for (auto & s : sets_) {
            for (size_t w = 0; w < WAYS; ++w) {
                s.stamps[w] = s.row_ids[w] >= 0 ? 1u : 0u;
            }
        }
        clock_ = 2u;
    }
    return clock_++;
}

uint8_t * llama_ple_row_cache::slot_ptr(size_t set_idx, size_t way) {
    return data_.data() + (set_idx * WAYS + way) * row_stride_;
}

const uint8_t * llama_ple_row_cache::slot_ptr(size_t set_idx, size_t way) const {
    return data_.data() + (set_idx * WAYS + way) * row_stride_;
}

void llama_ple_row_cache::dequant_row(const uint8_t * src, float * dst) const {
    if (type_ == GGML_TYPE_F32) {
        std::memcpy(dst, src, row_bytes_);
    } else {
        to_float_fn_(src, dst, n_embd_);
    }
}

void llama_ple_row_cache::pread_exact(void * dst, size_t len, uint64_t offset) const {
    size_t done = 0;
    uint8_t * out = static_cast<uint8_t *>(dst);
#if defined(_WIN32)
    while (done < len) {
        OVERLAPPED ov = {};
        const uint64_t cur = offset + done;
        ov.Offset     = (DWORD) (cur & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD) (cur >> 32);
        DWORD got = 0;
        const DWORD want = (DWORD) std::min<size_t>(len - done, 0x7FFFFFFFu);
        if (!ReadFile((HANDLE) file_handle_, out + done, want, &got, &ov) || got == 0) {
            throw std::runtime_error(format("llama_ple_row_cache: ReadFile failed at offset %llu", (unsigned long long) cur));
        }
        done += (size_t) got;
    }
#else
    while (done < len) {
        const ssize_t n = ::pread(fd_, out + done, len - done, (off_t) (offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(format("llama_ple_row_cache: pread failed at offset %llu: %s",
                    (unsigned long long) (offset + done), std::strerror(errno)));
        }
        if (n == 0) {
            throw std::runtime_error(format("llama_ple_row_cache: unexpected EOF at offset %llu",
                    (unsigned long long) (offset + done)));
        }
        done += (size_t) n;
    }
#endif
}

void llama_ple_row_cache::advise_dontneed_locked() {
#if defined(__linux__)
    const uint64_t total_len = (uint64_t) n_rows_ * (uint64_t) row_bytes_;
    (void) ::posix_fadvise(fd_, (off_t) base_offset_, (off_t) total_len, POSIX_FADV_DONTNEED);
#endif
    misses_since_advise_ = 0;
}

void llama_ple_row_cache::fetch_raw_row(int32_t row_id, void * dst_raw) {
    GGML_ASSERT(row_id >= 0 && (int64_t) row_id < n_rows_);

    std::lock_guard<std::mutex> lock(mtx_);
    const size_t sidx = set_index(row_id);
    cache_set & cset  = sets_[sidx];

    for (size_t w = 0; w < WAYS; ++w) {
        if (cset.row_ids[w] == row_id) {
            cset.stamps[w] = next_clock_locked();
            ++stat_hits_;
            std::memcpy(dst_raw, slot_ptr(sidx, w), row_bytes_);
            return;
        }
    }

    size_t victim = 0;
    uint32_t min_stamp = std::numeric_limits<uint32_t>::max();
    for (size_t w = 0; w < WAYS; ++w) {
        if (cset.row_ids[w] < 0) {
            victim = w;
            break;
        }
        if (cset.stamps[w] < min_stamp) {
            min_stamp = cset.stamps[w];
            victim = w;
        }
    }
    if (cset.row_ids[victim] >= 0) {
        ++stat_evictions_;
    }

    uint8_t * dst = slot_ptr(sidx, victim);
    pread_exact(dst, row_bytes_, base_offset_ + (uint64_t) row_id * (uint64_t) row_bytes_);
    cset.row_ids[victim] = row_id;
    cset.stamps[victim]  = next_clock_locked();
    ++stat_misses_;
    stat_bytes_read_ += row_bytes_;
    ++misses_since_advise_;
    if (misses_since_advise_ >= 4096u) {
        advise_dontneed_locked();
    }

    std::memcpy(dst_raw, dst, row_bytes_);
}

void llama_ple_row_cache::gather_f32(const int32_t * row_ids, size_t count, float * dst_f32) {
    std::lock_guard<std::mutex> lock(mtx_);

    miss_scratch_.clear();
    miss_scratch_.reserve(count);

    // Pass 1: serve all cache hits immediately
    for (size_t i = 0; i < count; ++i) {
        const int32_t rid = row_ids[i];
        GGML_ASSERT(rid >= 0 && (int64_t) rid < n_rows_);

        const size_t sidx = set_index(rid);
        cache_set & cset  = sets_[sidx];

        bool hit = false;
        for (size_t w = 0; w < WAYS; ++w) {
            if (cset.row_ids[w] == rid) {
                cset.stamps[w] = next_clock_locked();
                ++stat_hits_;
                dequant_row(slot_ptr(sidx, w), dst_f32 + i * (size_t) n_embd_);
                hit = true;
                break;
            }
        }
        if (!hit) {
            miss_scratch_.push_back({ rid, i });
        }
    }

    if (miss_scratch_.empty()) {
        return;
    }

    // Pass 2: sort misses by ascending file offset and deduplicate before issuing pread()
    std::sort(miss_scratch_.begin(), miss_scratch_.end(), [](const miss_item & a, const miss_item & b) {
        return a.row_id < b.row_id;
    });

    uint64_t batch_unique_misses = 0;
    size_t idx = 0;
    while (idx < miss_scratch_.size()) {
        const int32_t rid = miss_scratch_[idx].row_id;
        size_t end = idx + 1;
        while (end < miss_scratch_.size() && miss_scratch_[end].row_id == rid) {
            ++end;
        }

        const size_t sidx = set_index(rid);
        cache_set & cset  = sets_[sidx];

        size_t victim = 0;
        uint32_t min_stamp = std::numeric_limits<uint32_t>::max();
        for (size_t w = 0; w < WAYS; ++w) {
            if (cset.row_ids[w] < 0) {
                victim = w;
                break;
            }
            if (cset.stamps[w] < min_stamp) {
                min_stamp = cset.stamps[w];
                victim = w;
            }
        }
        if (cset.row_ids[victim] >= 0) {
            ++stat_evictions_;
        }

        uint8_t * slot = slot_ptr(sidx, victim);
        pread_exact(slot, row_bytes_, base_offset_ + (uint64_t) rid * (uint64_t) row_bytes_);
        cset.row_ids[victim] = rid;
        cset.stamps[victim]  = next_clock_locked();

        ++stat_misses_;
        ++batch_unique_misses;
        stat_bytes_read_ += row_bytes_;

        // Dequantize once and copy to any duplicate positions in the same batch
        float * first_dst = dst_f32 + miss_scratch_[idx].out_idx * (size_t) n_embd_;
        dequant_row(slot, first_dst);
        for (size_t j = idx + 1; j < end; ++j) {
            ++stat_hits_;
            std::memcpy(dst_f32 + miss_scratch_[j].out_idx * (size_t) n_embd_, first_dst, (size_t) n_embd_ * sizeof(float));
        }

        idx = end;
    }

    // Release OS page-cache pages periodically so kernel cache never bloats on laptops
    misses_since_advise_ += batch_unique_misses;
    if (misses_since_advise_ >= 4096u || batch_unique_misses >= 256u) {
        advise_dontneed_locked();
    }
}

llama_ple_row_cache::stats llama_ple_row_cache::get_stats() const {
    std::lock_guard<std::mutex> lock(mtx_);
    stats s;
    s.hits          = stat_hits_;
    s.misses        = stat_misses_;
    s.evictions     = stat_evictions_;
    s.bytes_read    = stat_bytes_read_;
    s.n_sets        = n_sets_;
    s.capacity_rows = n_sets_ * WAYS;
    s.memory_bytes  = mem_bytes_;
    return s;
}
