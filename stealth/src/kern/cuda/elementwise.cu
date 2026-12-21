#include "../act_math.h"
#include "../copy_offsets.h"
#include "elementwise.cuh"
#include "stealth/cuda_check.h"
#include "stealth/kern/elementwise.h"

namespace stealth::kern::cuda {
namespace {

// layout is one row, so i is the row-major index that EvenExp reads.
__global__ void act_fwd_kernel(Act act, Moments in, Moments out, float* jcb,
                               MatrixLayout layout) {
    for_each_element(layout, [&](int, int i) {
        const ActAt at = act_at(act, in.mu[i], in.var[i], i);
        out.mu[i] = at.mu;
        out.var[i] = at.var;
        jcb[i] = at.jcb;
    });
}

__global__ void act_bwd_kernel(MomentsDelta dout, const float* jcb,
                               MomentsDelta din, MatrixLayout layout) {
    for_each_element(layout, [&](int, int i) {
        din.dmu[i] = jcb[i] * dout.dmu[i];
        din.dvar[i] = jcb[i] * dout.dvar[i] * jcb[i];
    });
}

__global__ void add_kernel(Moments a, Moments b, Moments out,
                           MatrixLayout layout) {
    for_each_element(layout, [&](int, int i) {
        out.mu[i] = a.mu[i] + b.mu[i];
        out.var[i] = a.var[i] + b.var[i];
    });
}

__global__ void mul_const_kernel(Moments in, float c, Moments out,
                                 MatrixLayout layout) {
    for_each_element(layout, [&](int, int i) {
        out.mu[i] = c * in.mu[i];
        out.var[i] = c * c * in.var[i];
    });
}

__global__ void copy_kernel(Moments src, Moments dst, CopyLayout layout,
                            size_t size) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size; i += stride) {
        const CopyOffsets at = copy_offsets(layout, i);
        dst.mu[at.dst] = src.mu[at.src];
        dst.var[at.dst] = src.var[at.src];
    }
}

}  // namespace

void act_fwd(Act act, const Moments& in, const Moments& out, float* jcb,
             Stream stream) {
    const MatrixLayout layout = row_vector(static_cast<int>(in.shape.size()));
    act_fwd_kernel<<<elementwise_blocks(layout), kElementwiseThreads, 0,
                     stream>>>(act, in, out, jcb, layout);
    check_cuda(cudaGetLastError(), "act_fwd");
}

void act_bwd(const MomentsDelta& dout, const float* jcb,
             const MomentsDelta& din, Stream stream) {
    const MatrixLayout layout = row_vector(static_cast<int>(dout.shape.size()));
    act_bwd_kernel<<<elementwise_blocks(layout), kElementwiseThreads, 0,
                     stream>>>(dout, jcb, din, layout);
    check_cuda(cudaGetLastError(), "act_bwd");
}

void add(const Moments& a, const Moments& b, const Moments& out,
         Stream stream) {
    const MatrixLayout layout = row_vector(static_cast<int>(out.shape.size()));
    add_kernel<<<elementwise_blocks(layout), kElementwiseThreads, 0, stream>>>(
        a, b, out, layout);
    check_cuda(cudaGetLastError(), "add");
}

void mul_const(const Moments& in, float c, const Moments& out, Stream stream) {
    const MatrixLayout layout = row_vector(static_cast<int>(out.shape.size()));
    mul_const_kernel<<<elementwise_blocks(layout), kElementwiseThreads, 0,
                       stream>>>(in, c, out, layout);
    check_cuda(cudaGetLastError(), "mul_const");
}

void zero(const Moments& out, Stream stream) {
    const size_t bytes = out.shape.size() * sizeof(float);
    check_cuda(cudaMemsetAsync(out.mu, 0, bytes, stream), "zero");
    check_cuda(cudaMemsetAsync(out.var, 0, bytes, stream), "zero");
}

void copy(const Moments& src, const Moments& dst, const CopyLayout& layout,
          Stream stream) {
    const size_t size = layout.size();
    const int blocks = elementwise_blocks(row_vector(static_cast<int>(size)));
    copy_kernel<<<blocks, kElementwiseThreads, 0, stream>>>(src, dst, layout,
                                                            size);
    check_cuda(cudaGetLastError(), "copy");
}

}  // namespace stealth::kern::cuda
