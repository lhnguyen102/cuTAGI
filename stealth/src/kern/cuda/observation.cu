#include "../observation_math.h"
#include "elementwise.cuh"
#include "stealth/cuda_check.h"
#include "stealth/kern/observation.h"

namespace stealth::kern::cuda {
namespace {

template <class DeltaAtFn>
__global__ void observe_each_kernel(MomentsDelta dout, MatrixLayout layout,
                                    DeltaAtFn delta_at) {
    for_each_element(layout, [&](int, int i) {
        const DeltaAt at = delta_at(i);
        dout.dmu[i] = at.dmu;
        dout.dvar[i] = at.dvar;
    });
}

template <class DeltaAtFn>
void observe_each(const MomentsDelta& dout, Stream stream, const char* name,
                  DeltaAtFn delta_at) {
    const MatrixLayout layout = row_vector(static_cast<int>(dout.shape.size()));
    observe_each_kernel<<<elementwise_blocks(layout), kElementwiseThreads, 0,
                          stream>>>(dout, layout, delta_at);
    check_cuda(cudaGetLastError(), name);
}

// layout has one element per pair.
__global__ void observe_heteroscedastic_kernel(Moments out, const float* y,
                                               MomentsDelta dout,
                                               MatrixLayout layout) {
    for_each_element(layout, [&](int, int pair) {
        const int i = 2 * pair;
        const HeteroscedasticAt at = heteroscedastic_at(
            out.mu[i], out.var[i], out.mu[i + 1], out.var[i + 1], y[pair]);
        dout.dmu[i] = at.mean.dmu;
        dout.dvar[i] = at.mean.dvar;
        dout.dmu[i + 1] = at.noise.dmu;
        dout.dvar[i + 1] = at.noise.dvar;
    });
}

}  // namespace

void observe_gaussian(const Moments& out, const float* y, const float* var_obs,
                      const MomentsDelta& dout, Stream stream) {
    observe_each(dout, stream, "observe_gaussian", [=] __device__(int i) {
        return gaussian_at(out.mu[i], out.var[i], y[i], var_obs[i]);
    });
}

void observe_from_grad(const Moments& out, const float* grad,
                       const float* fisher, const MomentsDelta& dout,
                       Stream stream) {
    observe_each(dout, stream, "observe_from_grad", [=] __device__(int i) {
        return from_grad_at(out.var[i], grad[i], fisher[i]);
    });
}

void observe_heteroscedastic(const Moments& out, const float* y,
                             const MomentsDelta& dout, Stream stream) {
    const MatrixLayout layout =
        row_vector(static_cast<int>(out.shape.size() / 2));
    observe_heteroscedastic_kernel<<<elementwise_blocks(layout),
                                     kElementwiseThreads, 0, stream>>>(
        out, y, dout, layout);
    check_cuda(cudaGetLastError(), "observe_heteroscedastic");
}

}  // namespace stealth::kern::cuda
