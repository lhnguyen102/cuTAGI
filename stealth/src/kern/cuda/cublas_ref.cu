#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "cublas_ref.h"
#include "elementwise.cuh"
#include "stealth/cuda_check.h"

namespace stealth::kern::cuda {
namespace {

void check_cublas(cublasStatus_t status, const char* caller) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(caller) + ": " +
                                 cublasGetStatusString(status));
    }
}

// One handle per device, set to run on `stream`. Never destroyed: cuBLAS
// teardown after the CUDA runtime has shut down is undefined.
cublasHandle_t cublas_handle(Stream stream) {
    static std::vector<cublasHandle_t> handles;
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cublas_handle");
    if (handles.size() <= static_cast<size_t>(device)) {
        handles.resize(device + 1, nullptr);
    }
    if (handles[device] == nullptr) {
        check_cublas(cublasCreate(&handles[device]), "cublasCreate");
    }
    check_cublas(cublasSetStream(handles[device], stream), "cublasSetStream");
    return handles[device];
}

// cuBLAS reads column-major storage: (line length, number of lines).
struct Operand {
    const float* data;
    cublasOperation_t op;
    int line_stride;
};

// The operand whose op() is x, or x^T when `transpose` is set.
Operand operand(const float* data, const MatrixLayout& x, bool transpose) {
    const bool is_row_major = x.col_stride == 1;
    if (!is_row_major && x.row_stride != 1) {
        throw std::invalid_argument(
            "contract_cublas: matrix is not contiguous along an index");
    }
    // With a single line the stride is arbitrary, but cuBLAS still checks it.
    const size_t line_stride = is_row_major
                                   ? std::max<size_t>(x.row_stride, x.cols)
                                   : std::max<size_t>(x.col_stride, x.rows);
    return {data, is_row_major == transpose ? CUBLAS_OP_N : CUBLAS_OP_T,
            static_cast<int>(line_stride)};
}

// out = left right^T + beta out
void gemm(const float* left, const MatrixLayout& left_layout,
          const float* right, const MatrixLayout& right_layout, float beta,
          float* out, const MatrixLayout& out_layout, Stream stream) {
    if (out_layout.col_stride != 1 && out_layout.row_stride == 1) {
        gemm(right, right_layout, left, left_layout, beta, out,
             transposed(out_layout), stream);
        return;
    }
    // A row-major out is the column-major out^T = right left^T.
    const Operand first = operand(right, right_layout, false);
    const Operand second = operand(left, left_layout, true);
    const int line_stride = operand(out, out_layout, true).line_stride;
    const float alpha = 1.0f;
    check_cublas(cublasSgemm(cublas_handle(stream), first.op, second.op,
                             out_layout.cols, out_layout.rows, left_layout.cols,
                             &alpha, first.data, first.line_stride, second.data,
                             second.line_stride, &beta, out, line_stride),
                 "cublasSgemm");
}

__global__ void square_kernel(MomentsView x, float* out,
                              MatrixLayout out_layout) {
    for_each_element(out_layout, [&](int row, int col) {
        const size_t i = x.layout(row, col);
        const float var = x.var != nullptr ? x.var[i] : 0.0f;
        out[out_layout(row, col)] = x.mu[i] * x.mu[i] + var;
    });
}

// out = x.mu^2 + x.var
void square(const MomentsView& x, float* out, const MatrixLayout& out_layout,
            Stream stream) {
    square_kernel<<<elementwise_blocks(out_layout), kElementwiseThreads, 0,
                    stream>>>(x, out, out_layout);
    check_cuda(cudaGetLastError(), "contract_cublas: square");
}

}  // namespace

void contract_cublas(const MomentsView& left, const MomentsView& right,
                     const MomentsView& out, Workspace& workspace,
                     Stream stream) {
    const MatrixLayout left_dense = dense_like(left.layout);
    const MatrixLayout right_dense = dense_like(right.layout);
    float* left_square =
        workspace.reserve(left_dense.size() + right_dense.size());
    float* right_square = left_square + left_dense.size();

    gemm(left.mu, left.layout, right.mu, right.layout, 0.0f, out.mu, out.layout,
         stream);
    if (left.var != nullptr) {
        square({right.mu, nullptr, right.layout}, right_square, right_dense,
               stream);
        gemm(left.var, left.layout, right_square, right_dense, 0.0f, out.var,
             out.layout, stream);
    }
    if (right.var != nullptr) {
        square(left, left_square, left_dense, stream);
        gemm(left_square, left_dense, right.var, right.layout,
             left.var != nullptr ? 1.0f : 0.0f, out.var, out.layout, stream);
    }
}

}  // namespace stealth::kern::cuda
