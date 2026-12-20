#pragma once

#include <cstddef>

#include "stealth/moments.h"

namespace stealth {

// Plain strides instead of a cute::Layout: CuTe headers need the CUDA toolkit,
// and the CPU adapter must compile without it.
struct MatrixLayout {
    int rows;
    int cols;
    size_t row_stride;
    size_t col_stride;

    constexpr size_t size() const { return static_cast<size_t>(rows) * cols; }

    constexpr size_t operator()(int row, int col) const {
        return row * row_stride + col * col_stride;
    }
};

inline MatrixLayout transposed(const MatrixLayout& x) {
    return {x.cols, x.rows, x.col_stride, x.row_stride};
}

// The same matrix without gaps, its elements in the same memory order.
inline MatrixLayout dense_like(const MatrixLayout& x) {
    const size_t rows = x.rows;
    const size_t cols = x.cols;
    return x.col_stride == 1 ? MatrixLayout{x.rows, x.cols, cols, 1}
                             : MatrixLayout{x.rows, x.cols, 1, rows};
}

struct MomentsView {
    float* mu;
    float* var;
    MatrixLayout layout;
};

struct MomentsDeltaView {
    float* dmu;
    float* dvar;
    MatrixLayout layout;
};

// All dimensions but the last are batch dimensions.
inline MatrixLayout row_major(const Shape& shape) {
    const int cols = shape.dims[shape.rank - 1];
    const int rows = static_cast<int>(shape.size() / cols);
    return {rows, cols, static_cast<size_t>(cols), 1};
}

// A weight stored [out, in] read as the (K, N) = (in, out) operand B.
inline MatrixLayout k_major_weight(const Shape& shape) {
    const int out = shape.dims[0];
    const int in = shape.dims[1];
    return {in, out, 1, static_cast<size_t>(in)};
}

inline MomentsView row_major(const Moments& x) {
    return {x.mu, x.var, row_major(x.shape)};
}

inline MomentsDeltaView row_major(const MomentsDelta& x) {
    return {x.dmu, x.dvar, row_major(x.shape)};
}

inline MomentsView k_major_weight(const Moments& x) {
    return {x.mu, x.var, k_major_weight(x.shape)};
}

inline MomentsDeltaView k_major_weight(const MomentsDelta& x) {
    return {x.dmu, x.dvar, k_major_weight(x.shape)};
}

}  // namespace stealth
