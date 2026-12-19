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

    size_t operator()(int row, int col) const {
        return row * row_stride + col * col_stride;
    }
};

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

inline MatrixLayout row_major(const Shape& shape) {
    const int rows = shape.dims[0];
    const int cols = shape.dims[1];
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
