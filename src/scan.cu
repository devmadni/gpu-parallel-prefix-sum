// Parallel prefix sum kernels and drivers.
// Author: Madni Sagheer (SP24-BSCS-0056)
#include "scan.hpp"
#include "layout.cuh"

#include <algorithm>
#include <stdexcept>

namespace pscan {
namespace {

constexpr int kThreads = 256;  // thread-block size of the simple global kernels

inline unsigned gridFor(std::size_t items, std::size_t perBlock)
{
    return static_cast<unsigned>((items + perBlock - 1) / perBlock);
}

// ---------------------------------------------------------------------------
// Block-level Blelloch scan in shared memory.
// Each block owns B elements and uses B/2 threads (one per bottom tree node).
// Writes the exclusive (or inclusive) scan of the block and the block total.
// ---------------------------------------------------------------------------
template <int B, Layout L>
__global__ void scanBlockKernel(const std::uint32_t* in, std::uint32_t* out,
                                std::uint32_t* totals, std::size_t n,
                                bool inclusive, int reps)
{
    __shared__ std::uint32_t s[sharedWords<L, B>()];

    const int tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * B;

    // Load: the last block may be partial, so missing elements become zero.
    for (int k = tid; k < B; k += B / 2) {
        const std::size_t g = base + k;
        s[slot<L>(k)] = g < n ? in[g] : 0u;
    }
    __syncthreads();

    std::uint32_t total = 0;
    for (int r = 0; r < reps; ++r) {
        // Up-sweep (reduce): build the partial-sum tree.
        for (int stride = 1; stride < B; stride <<= 1) {
            if (tid < B / (2 * stride)) {
                const int right = (tid + 1) * 2 * stride - 1;
                const int left = right - stride;
                s[slot<L>(right)] += s[slot<L>(left)];
            }
            __syncthreads();
        }

        // The root holds the block total. Replace it with the identity (0).
        if (tid == 0) {
            total = s[slot<L>(B - 1)];
            s[slot<L>(B - 1)] = 0;
        }
        __syncthreads();

        // Down-sweep: pass prefixes from the root back to the leaves.
        for (int stride = B / 2; stride >= 1; stride >>= 1) {
            if (tid < B / (2 * stride)) {
                const int right = (tid + 1) * 2 * stride - 1;
                const int left = right - stride;
                const std::uint32_t t = s[slot<L>(left)];
                s[slot<L>(left)] = s[slot<L>(right)];
                s[slot<L>(right)] += t;
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < B; k += B / 2) {
        const std::size_t g = base + k;
        if (g < n) {
            const std::uint32_t own = inclusive ? in[g] : 0u;  // read before write (in-place safe)
            out[g] = s[slot<L>(k)] + own;
        }
    }
    if (tid == 0) totals[blockIdx.x] = total;
}

// Adds the scanned block total (sum of all earlier blocks) to every element.
template <int B>
__global__ void addOffsetKernel(std::uint32_t* out, const std::uint32_t* offsets, std::size_t n)
{
    const std::uint32_t offset = offsets[blockIdx.x];
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * B;
    for (int k = threadIdx.x; k < B; k += blockDim.x) {
        const std::size_t g = base + k;
        if (g < n) out[g] += offset;
    }
}

template <int B, Layout L>
void launchScan(const std::uint32_t* in, std::uint32_t* out, std::uint32_t* totals,
                std::size_t n, bool inclusive, int reps)
{
    scanBlockKernel<B, L><<<gridFor(n, B), B / 2>>>(in, out, totals, n, inclusive, reps);
    CUDA_CHECK(cudaGetLastError());
}

template <int B>
void launchScan(Layout layout, const std::uint32_t* in, std::uint32_t* out,
                std::uint32_t* totals, std::size_t n, bool inclusive, int reps)
{
    switch (layout) {
        case Layout::Linear: launchScan<B, Layout::Linear>(in, out, totals, n, inclusive, reps); break;
        case Layout::Padded: launchScan<B, Layout::Padded>(in, out, totals, n, inclusive, reps); break;
        case Layout::Skewed: launchScan<B, Layout::Skewed>(in, out, totals, n, inclusive, reps); break;
    }
}

void dispatchScan(int blockSize, Layout layout, const std::uint32_t* in, std::uint32_t* out,
                  std::uint32_t* totals, std::size_t n, bool inclusive, int reps)
{
    switch (blockSize) {
        case 128:  launchScan<128>(layout, in, out, totals, n, inclusive, reps); break;
        case 256:  launchScan<256>(layout, in, out, totals, n, inclusive, reps); break;
        case 512:  launchScan<512>(layout, in, out, totals, n, inclusive, reps); break;
        case 1024: launchScan<1024>(layout, in, out, totals, n, inclusive, reps); break;
        case 2048: launchScan<2048>(layout, in, out, totals, n, inclusive, reps); break;
        default: throw std::invalid_argument("unsupported block size");
    }
}

void dispatchAdd(int blockSize, std::uint32_t* out, const std::uint32_t* offsets, std::size_t n)
{
    const unsigned grid = gridFor(n, blockSize);
    switch (blockSize) {
        case 128:  addOffsetKernel<128><<<grid, 128>>>(out, offsets, n); break;
        case 256:  addOffsetKernel<256><<<grid, 256>>>(out, offsets, n); break;
        case 512:  addOffsetKernel<512><<<grid, 256>>>(out, offsets, n); break;
        case 1024: addOffsetKernel<1024><<<grid, 256>>>(out, offsets, n); break;
        case 2048: addOffsetKernel<2048><<<grid, 256>>>(out, offsets, n); break;
        default: throw std::invalid_argument("unsupported block size");
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Baseline kernels (global memory only).
// ---------------------------------------------------------------------------
__global__ void hillisSteeleKernel(const std::uint32_t* in, std::uint32_t* out,
                                   std::size_t n, std::size_t offset)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i >= offset ? in[i] + in[i - offset] : in[i];
}

__global__ void shiftRightKernel(const std::uint32_t* in, std::uint32_t* out, std::size_t n)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i == 0 ? 0u : in[i - 1];
}

__global__ void upSweepKernel(std::uint32_t* data, std::size_t nodes, std::size_t stride)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < nodes) {
        const std::size_t right = (i + 1) * 2 * stride - 1;
        data[right] += data[right - stride];
    }
}

__global__ void downSweepKernel(std::uint32_t* data, std::size_t nodes, std::size_t stride)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < nodes) {
        const std::size_t right = (i + 1) * 2 * stride - 1;
        const std::size_t left = right - stride;
        const std::uint32_t t = data[left];
        data[left] = data[right];
        data[right] += t;
    }
}

std::uint32_t* deviceAlloc(std::size_t count)
{
    std::uint32_t* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, std::max<std::size_t>(count, 1) * sizeof(std::uint32_t)));
    return p;
}

}  // namespace

const char* layoutName(Layout layout)
{
    switch (layout) {
        case Layout::Linear: return "linear";
        case Layout::Padded: return "padded";
        case Layout::Skewed: return "skewed";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// ScanPlan: multi-block, multi-level driver.
// ---------------------------------------------------------------------------
ScanPlan::ScanPlan(std::size_t maxN, int blockSize, Layout layout)
    : maxN_(maxN), blockSize_(blockSize), layout_(layout)
{
    if (blockSize != 128 && blockSize != 256 && blockSize != 512 &&
        blockSize != 1024 && blockSize != 2048) {
        throw std::invalid_argument("block size must be 128, 256, 512, 1024 or 2048");
    }
    // Level 0 needs one total per block, level 1 one total per block of totals, ...
    std::size_t m = std::max<std::size_t>(maxN, 1);
    do {
        m = (m + blockSize - 1) / blockSize;
        sums_.push_back(deviceAlloc(m));
    } while (m > 1);
}

ScanPlan::~ScanPlan()
{
    for (std::uint32_t* p : sums_) cudaFree(p);
}

void ScanPlan::scanLevel(const std::uint32_t* in, std::uint32_t* out, std::size_t n,
                         std::size_t level, bool inclusive)
{
    const std::size_t blocks = (n + blockSize_ - 1) / blockSize_;
    std::uint32_t* totals = sums_[level];

    // 1) Scan every block independently and record its total.
    dispatchScan(blockSize_, layout_, in, out, totals, n, inclusive, 1);
    if (blocks == 1) return;

    // 2) Exclusive-scan the totals (recursively, in place).
    scanLevel(totals, totals, blocks, level + 1, false);

    // 3) Add each block's offset to its elements.
    dispatchAdd(blockSize_, out, totals, n);
}

void ScanPlan::exclusiveScan(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n)
{
    if (n == 0) return;
    if (n > maxN_) throw std::invalid_argument("n is larger than the plan");
    scanLevel(d_in, d_out, n, 0, false);
}

void ScanPlan::inclusiveScan(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n)
{
    if (n == 0) return;
    if (n > maxN_) throw std::invalid_argument("n is larger than the plan");
    scanLevel(d_in, d_out, n, 0, true);
}

void ScanPlan::stressBlocks(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n, int reps)
{
    if (n == 0) return;
    if (n > maxN_) throw std::invalid_argument("n is larger than the plan");
    dispatchScan(blockSize_, layout_, d_in, d_out, sums_[0], n, false, reps);
}

// ---------------------------------------------------------------------------
// BaselinePlan
// ---------------------------------------------------------------------------
BaselinePlan::BaselinePlan(std::size_t maxN) : maxN_(maxN), pow2_(1)
{
    while (pow2_ < maxN) pow2_ <<= 1;
    a_ = deviceAlloc(pow2_);
    b_ = deviceAlloc(pow2_);
}

BaselinePlan::~BaselinePlan()
{
    cudaFree(a_);
    cudaFree(b_);
}

void BaselinePlan::hillisSteele(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n)
{
    if (n == 0) return;
    if (n > maxN_) throw std::invalid_argument("n is larger than the plan");
    CUDA_CHECK(cudaMemcpy(a_, d_in, n * sizeof(std::uint32_t), cudaMemcpyDeviceToDevice));
    std::uint32_t* src = a_;
    std::uint32_t* dst = b_;
    for (std::size_t offset = 1; offset < n; offset <<= 1) {
        hillisSteeleKernel<<<gridFor(n, kThreads), kThreads>>>(src, dst, n, offset);
        std::swap(src, dst);
    }
    shiftRightKernel<<<gridFor(n, kThreads), kThreads>>>(src, d_out, n);  // inclusive -> exclusive
    CUDA_CHECK(cudaGetLastError());
}

void BaselinePlan::blellochGlobal(const std::uint32_t* d_in, std::uint32_t* d_out, std::size_t n)
{
    if (n == 0) return;
    if (n > maxN_) throw std::invalid_argument("n is larger than the plan");
    std::size_t m = 1;
    while (m < n) m <<= 1;  // the tree needs a power of two

    CUDA_CHECK(cudaMemcpy(a_, d_in, n * sizeof(std::uint32_t), cudaMemcpyDeviceToDevice));
    if (m > n) CUDA_CHECK(cudaMemset(a_ + n, 0, (m - n) * sizeof(std::uint32_t)));

    for (std::size_t stride = 1; stride < m; stride <<= 1) {
        const std::size_t nodes = m / (2 * stride);
        upSweepKernel<<<gridFor(nodes, kThreads), kThreads>>>(a_, nodes, stride);
    }
    CUDA_CHECK(cudaMemset(a_ + m - 1, 0, sizeof(std::uint32_t)));
    for (std::size_t stride = m / 2; stride >= 1; stride >>= 1) {
        const std::size_t nodes = m / (2 * stride);
        downSweepKernel<<<gridFor(nodes, kThreads), kThreads>>>(a_, nodes, stride);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(d_out, a_, n * sizeof(std::uint32_t), cudaMemcpyDeviceToDevice));
}

// ---------------------------------------------------------------------------
// Static bank-conflict analysis (mirrors the index pattern of scanBlockKernel).
// ---------------------------------------------------------------------------
int bankConflictDegree(Layout layout, int blockSize, int stride)
{
    auto physical = [layout](unsigned i) {
        switch (layout) {
            case Layout::Linear: return slot<Layout::Linear>(i);
            case Layout::Padded: return slot<Layout::Padded>(i);
            default:             return slot<Layout::Skewed>(i);
        }
    };
    const int nodes = blockSize / (2 * stride);
    int worst = 0;
    for (int warp = 0; warp * 32 < nodes; ++warp) {
        int rightHits[kBanks] = {};
        int leftHits[kBanks] = {};
        for (int lane = 0; lane < 32 && warp * 32 + lane < nodes; ++lane) {
            const int right = (warp * 32 + lane + 1) * 2 * stride - 1;
            worst = std::max(worst, ++rightHits[physical(right) % kBanks]);
            worst = std::max(worst, ++leftHits[physical(right - stride) % kBanks]);
        }
    }
    return worst;
}

}  // namespace pscan
