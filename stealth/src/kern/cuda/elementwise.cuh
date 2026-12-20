#pragma once

#include <algorithm>

#include "stealth/moments_view.h"

namespace stealth::kern::cuda {

constexpr int kElementwiseThreads = 256;

__host__ __device__ inline MatrixLayout row_vector(int size) {
    return {1, size, static_cast<size_t>(size), 1};
}

inline int elementwise_blocks(const MatrixLayout& layout) {
    const size_t blocks =
        (layout.size() + kElementwiseThreads - 1) / kElementwiseThreads;
    return static_cast<int>(std::min<size_t>(blocks, 1024));
}

// Calls fn(row, col) for this thread's share of the matrix. A warp visits
// elements that are adjacent in memory.
template <class Fn>
__device__ void for_each_element(const MatrixLayout& layout, const Fn& fn) {
    const bool is_row_major = layout.col_stride == 1;
    const size_t line = is_row_major ? layout.cols : layout.rows;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < layout.size(); i += stride) {
        const int major = static_cast<int>(i / line);
        const int minor = static_cast<int>(i % line);
        is_row_major ? fn(major, minor) : fn(minor, major);
    }
}

}  // namespace stealth::kern::cuda
