// Shared-memory index mapping, used by both the kernels and the host analysis.
// Author: Madni Sagheer (SP24-BSCS-0056)
#pragma once

#include "scan.hpp"

namespace pscan {

// NVIDIA GPUs split shared memory into 32 banks of 4-byte words.
constexpr unsigned kBanks = 32;

// Physical shared-memory word used for logical element i.
template <Layout L>
__host__ __device__ __forceinline__ unsigned slot(unsigned i)
{
    if constexpr (L == Layout::Linear) {
        return i;
    } else if constexpr (L == Layout::Padded) {
        return i + (i >> 5);  // one empty word after every 32 elements
    } else {
        // Keep the 32-word row, but XOR three 5-bit fields to choose the bank.
        // Any 5 consecutive address bits then reach 5 different bank bits, so a
        // warp striding by any power of two touches 32 different banks.
        return (i & ~31u) | ((i ^ (i >> 5) ^ (i >> 10)) & 31u);
    }
}

template <Layout L, int B>
__host__ __device__ constexpr int sharedWords()
{
    return L == Layout::Padded ? B + B / static_cast<int>(kBanks) : B;
}

}  // namespace pscan
