// pscan: a small Thrust-style parallel prefix-sum (scan) library for CUDA.
// Author: Madni Sagheer (SP24-BSCS-0056)
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err_), __FILE__, __LINE__);         \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

namespace pscan {

// How a logical element index is placed in shared memory.
//   Linear : slot = i                        (bank conflicts at large strides)
//   Padded : slot = i + i/32                 (GPU Gems 3 style, fewer conflicts)
//   Skewed : XOR-permute i inside its 32-word row (no conflicts, no padding)
enum class Layout { Linear = 0, Padded = 1, Skewed = 2 };

const char* layoutName(Layout layout);

// Elements per thread block. 256 was among the fastest sizes on an RTX 3050.
constexpr int kDefaultBlock = 256;

// Work-efficient, multi-block Blelloch scan.
// All temporary buffers are allocated once, in the constructor.
class ScanPlan {
public:
    // blockSize must be 128, 256, 512, 1024 or 2048.
    ScanPlan(std::size_t maxN, int blockSize = kDefaultBlock, Layout layout = Layout::Skewed);
    ~ScanPlan();
    ScanPlan(const ScanPlan&) = delete;
    ScanPlan& operator=(const ScanPlan&) = delete;

    // d_in and d_out are device pointers; they may be the same pointer.
    void exclusiveScan(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n);
    void inclusiveScan(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n);

    // Shared-memory stress test: repeats the in-block tree `reps` times on one
    // level so that bank behaviour dominates. The output values are meaningless.
    void stressBlocks(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n, int reps);

    int blockSize() const { return blockSize_; }
    Layout layout() const { return layout_; }
    int levels() const { return static_cast<int>(sums_.size()); }

private:
    void scanLevel(const std::uint32_t* in, std::uint32_t* out, std::size_t n,
                   std::size_t level, bool inclusive);

    std::size_t maxN_;
    int blockSize_;
    Layout layout_;
    std::vector<std::uint32_t*> sums_;  // block totals, one buffer per level
};

// Baselines (same exclusive-scan result, used for comparison).
class BaselinePlan {
public:
    explicit BaselinePlan(std::size_t maxN);
    ~BaselinePlan();
    BaselinePlan(const BaselinePlan&) = delete;
    BaselinePlan& operator=(const BaselinePlan&) = delete;

    // Step-efficient but NOT work-efficient: O(n log n) additions.
    void hillisSteele(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n);
    // Work-efficient Blelloch done entirely in global memory, one kernel per tree level.
    void blellochGlobal(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n);

private:
    std::size_t maxN_;
    std::size_t pow2_;
    std::uint32_t* a_ = nullptr;
    std::uint32_t* b_ = nullptr;
};

// Applications built on top of the scan.
class Applications {
public:
    Applications(std::size_t maxN, int blockSize = kDefaultBlock, Layout layout = Layout::Skewed);
    ~Applications();
    Applications(const Applications&) = delete;
    Applications& operator=(const Applications&) = delete;

    // Stable stream compaction: keeps elements < threshold. Returns the kept count.
    std::size_t compact(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n,
                        std::uint32_t threshold);
    // LSD radix sort (1 bit per pass, 32 passes). Sorts d_keys in place.
    void radixSort(std::uint32_t* d_keys, std::size_t n);

private:
    ScanPlan plan_;
    std::size_t maxN_;
    std::uint32_t* flags_ = nullptr;
    std::uint32_t* index_ = nullptr;
    std::uint32_t* temp_ = nullptr;
    std::uint32_t* count_ = nullptr;
};

// Worst-case number of distinct words one warp requests from a single bank at the
// tree level whose child distance is `stride` (1 means conflict free).
int bankConflictDegree(Layout layout, int blockSize, int stride);

}  // namespace pscan
