#include "../act_math.h"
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

}  // namespace stealth::kern::cuda
