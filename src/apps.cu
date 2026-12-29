// Stream compaction and radix sort built on the scan library.
// Author: Madni Sagheer (SP24-BSCS-0056)
#include "scan.hpp"

#include <algorithm>
#include <stdexcept>

namespace pscan {
namespace {

constexpr int kThreads = 256;

inline unsigned gridFor(std::size_t n)
{
    return static_cast<unsigned>((n + kThreads - 1) / kThreads);
}

__device__ __forceinline__ std::size_t globalIndex()
{
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// ---- stream compaction ----------------------------------------------------
__global__ void predicateKernel(const std::uint32_t* in, std::uint32_t* flags,
                                std::size_t n, std::uint32_t threshold)
{
    const std::size_t i = globalIndex();
    if (i < n) flags[i] = in[i] < threshold ? 1u : 0u;
}

__global__ void compactScatterKernel(const std::uint32_t* in, const std::uint32_t* flags,
                                     const std::uint32_t* index, std::uint32_t* out, std::size_t n)
{
    const std::size_t i = globalIndex();
    if (i < n && flags[i]) out[index[i]] = in[i];
}

// ---- radix sort (split) ---------------------------------------------------
__global__ void zeroBitKernel(const std::uint32_t* keys, std::uint32_t* flags,
                              std::size_t n, int bit)
{
    const std::size_t i = globalIndex();
    if (i < n) flags[i] = ((keys[i] >> bit) & 1u) ^ 1u;
}

__global__ void countKernel(const std::uint32_t* flags, const std::uint32_t* index,
                            std::uint32_t* count, std::size_t n)
{
    *count = index[n - 1] + flags[n - 1];
}

__global__ void splitScatterKernel(const std::uint32_t* keys, const std::uint32_t* flags,
                                   const std::uint32_t* index, const std::uint32_t* zeros,
                                   std::uint32_t* out, std::size_t n)
{
    const std::size_t i = globalIndex();
    if (i < n) {
        // Keys with a 0 bit keep their order at the front, the rest follow.
        const std::size_t dst = flags[i] ? index[i] : *zeros + (i - index[i]);
        out[dst] = keys[i];
    }
}

}  // namespace

Applications::Applications(std::size_t maxN, int blockSize, Layout layout)
    : plan_(maxN, blockSize, layout), maxN_(maxN)
{
    const std::size_t bytes = std::max<std::size_t>(maxN, 1) * sizeof(std::uint32_t);
    CUDA_CHECK(cudaMalloc(&flags_, bytes));
    CUDA_CHECK(cudaMalloc(&index_, bytes));
    CUDA_CHECK(cudaMalloc(&temp_, bytes));
    CUDA_CHECK(cudaMalloc(&count_, sizeof(std::uint32_t)));
}

Applications::~Applications()
{
    cudaFree(flags_);
    cudaFree(index_);
    cudaFree(temp_);
    cudaFree(count_);
}

std::size_t Applications::compact(const std::uint32_t* d_in, std::uint32_t* d_out,
                                  std::size_t n, std::uint32_t threshold)
{
    if (n == 0) return 0;
    if (n > maxN_) throw std::invalid_argument("n is larger than the plan");
    predicateKernel<<<gridFor(n), kThreads>>>(d_in, flags_, n, threshold);
    plan_.exclusiveScan(flags_, index_, n);
    compactScatterKernel<<<gridFor(n), kThreads>>>(d_in, flags_, index_, d_out, n);
    countKernel<<<1, 1>>>(flags_, index_, count_, n);
    CUDA_CHECK(cudaGetLastError());

    std::uint32_t kept = 0;
    CUDA_CHECK(cudaMemcpy(&kept, count_, sizeof(kept), cudaMemcpyDeviceToHost));
    return kept;
}

void Applications::radixSort(std::uint32_t* d_keys, std::size_t n)
{
    if (n < 2) return;
    if (n > maxN_) throw std::invalid_argument("n is larger than the plan");
    std::uint32_t* src = d_keys;
    std::uint32_t* dst = temp_;
    for (int bit = 0; bit < 32; ++bit) {
        zeroBitKernel<<<gridFor(n), kThreads>>>(src, flags_, n, bit);
        plan_.exclusiveScan(flags_, index_, n);
        countKernel<<<1, 1>>>(flags_, index_, count_, n);
        splitScatterKernel<<<gridFor(n), kThreads>>>(src, flags_, index_, count_, dst, n);
        std::swap(src, dst);
    }
    CUDA_CHECK(cudaGetLastError());
    // 32 passes is even, so the sorted keys are back in d_keys.
}

}  // namespace pscan
