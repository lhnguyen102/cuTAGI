#include <algorithm>

#include "../row_act_math.h"
#include "stealth/cuda_check.h"
#include "stealth/kern/reduce.h"
#include "stealth/moments_view.h"

namespace stealth::kern::cuda {
namespace {

// One block per row, rows strided over the grid.
constexpr int kRowThreads = 256;
constexpr int kMaxRowBlocks = 4096;

struct FirstMax {
    float value;
    int index;
};

__device__ FirstMax first_max_of(FirstMax a, FirstMax b) {
    const bool b_first =
        b.value > a.value || (b.value == a.value && b.index < a.index);
    return b_first ? b : a;
}

__device__ float shfl_down(float x, int offset) {
    return __shfl_down_sync(0xffffffffu, x, offset);
}

__device__ FirstMax shfl_down(FirstMax x, int offset) {
    return {shfl_down(x.value, offset),
            __shfl_down_sync(0xffffffffu, x.index, offset)};
}

// Combines x over the block in a fixed order, so the result is the same on
// every run, and returns it to every thread.
template <class T, class Combine>
__device__ T block_reduce(T x, const Combine& combine) {
    __shared__ T warp_parts[kRowThreads / 32];
    __shared__ T total;
    for (int offset = 16; offset > 0; offset /= 2) {
        x = combine(x, shfl_down(x, offset));
    }
    if (threadIdx.x % 32 == 0) warp_parts[threadIdx.x / 32] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        T t = warp_parts[0];
        for (int w = 1; w < kRowThreads / 32; w++)
            t = combine(t, warp_parts[w]);
        total = t;
    }
    __syncthreads();
    const T result = total;
    // The next call writes warp_parts and total again.
    __syncthreads();
    return result;
}

template <class Term>
__device__ float row_sum(int cols, const Term& term) {
    float sum = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) sum += term(j);
    return block_reduce(sum, [](float a, float b) { return a + b; });
}

template <class At>
__device__ void write_row(int cols, const At& at, float* mu_out, float* var_out,
                          float* rho) {
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const RowActAt a = at(j);
        mu_out[j] = a.mu;
        var_out[j] = a.var;
        rho[j] = a.rho;
    }
}

__device__ void row_fwd(RowAct act, const float* mu, const float* var, int cols,
                        float* mu_out, float* var_out, float* rho) {
    switch (act) {
        case RowAct::kSoftmax: {
            // Index 0 when no mu beats -inf (all NaN), as kern::cpu.
            FirstMax first{-INFINITY, 0};
            for (int j = threadIdx.x; j < cols; j += blockDim.x) {
                first = first_max_of(first, {mu[j], j});
            }
            first = block_reduce(first, [](FirstMax a, FirstMax b) {
                return first_max_of(a, b);
            });
            SoftmaxRow row{first.value, var[first.index], 0.0f};
            row.sum_exp =
                row_sum(cols, [&](int j) { return expf(mu[j] - row.mu_max); });
            write_row(
                cols, [&](int j) { return softmax_at(mu[j], var[j], row); },
                mu_out, var_out, rho);
            return;
        }
        case RowAct::kRemax: {
            const float mu_sum = row_sum(
                cols, [&](int j) { return mixture_relu_at(mu[j], var[j]).mu; });
            const float var_sum = row_sum(cols, [&](int j) {
                return mixture_relu_at(mu[j], var[j]).var;
            });
            const LogNormalSum row = log_normal_sum(mu_sum, var_sum);
            const float sum_mu_a = row_sum(cols, [&](int j) {
                return remax_unnormalized(mu[j], var[j], row).mu;
            });
            write_row(
                cols,
                [&](int j) { return remax_at(mu[j], var[j], row, sum_mu_a); },
                mu_out, var_out, rho);
            return;
        }
        case RowAct::kClosedFormSoftmax: {
            const float mu_sum = row_sum(
                cols, [&](int j) { return exp_moments(mu[j], var[j]).mu; });
            const float var_sum = row_sum(
                cols, [&](int j) { return exp_moments(mu[j], var[j]).var; });
            const LogNormalSum row = log_normal_sum(mu_sum, var_sum);
            write_row(
                cols,
                [&](int j) {
                    return closed_form_softmax_at(mu[j], var[j], row);
                },
                mu_out, var_out, rho);
            return;
        }
    }
}

__global__ void row_act_fwd_kernel(RowAct act, Moments in, Moments out,
                                   float* rho, MatrixLayout layout) {
    for (int r = blockIdx.x; r < layout.rows; r += gridDim.x) {
        const size_t base = layout(r, 0);
        row_fwd(act, in.mu + base, in.var + base, layout.cols, out.mu + base,
                out.var + base, rho + base);
    }
}

__global__ void row_act_bwd_kernel(MomentsDelta dout, const float* mu_out,
                                   const float* rho, MomentsDelta din,
                                   MatrixLayout layout) {
    for (int r = blockIdx.x; r < layout.rows; r += gridDim.x) {
        const size_t base = layout(r, 0);
        const float* dmu = dout.dmu + base;
        const float* dvar = dout.dvar + base;
        const float* mu = mu_out + base;
        const float sum_mu_dmu =
            row_sum(layout.cols, [&](int j) { return mu[j] * dmu[j]; });
        const float sum_mu2_dvar = row_sum(
            layout.cols, [&](int j) { return mu[j] * mu[j] * dvar[j]; });
        for (int j = threadIdx.x; j < layout.cols; j += blockDim.x) {
            const RowDelta d =
                row_delta_at(dmu[j], dvar[j], mu[j], rho[base + j], sum_mu_dmu,
                             sum_mu2_dvar);
            din.dmu[base + j] = d.dmu;
            din.dvar[base + j] = d.dvar;
        }
    }
}

int row_blocks(const MatrixLayout& layout) {
    return std::min(layout.rows, kMaxRowBlocks);
}

}  // namespace

void row_act_fwd(RowAct act, const Moments& in, const Moments& out, float* rho,
                 Stream stream) {
    const MatrixLayout layout = row_major(in.shape);
    row_act_fwd_kernel<<<row_blocks(layout), kRowThreads, 0, stream>>>(
        act, in, out, rho, layout);
    check_cuda(cudaGetLastError(), "row_act_fwd");
}

void row_act_bwd(const MomentsDelta& dout, const float* mu_out,
                 const float* rho, const MomentsDelta& din, Stream stream) {
    const MatrixLayout layout = row_major(dout.shape);
    row_act_bwd_kernel<<<row_blocks(layout), kRowThreads, 0, stream>>>(
        dout, mu_out, rho, din, layout);
    check_cuda(cudaGetLastError(), "row_act_bwd");
}

}  // namespace stealth::kern::cuda
