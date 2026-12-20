#include "elementwise.cuh"
#include "stealth/cuda_check.h"
#include "stealth/kern/update.h"

namespace stealth::kern::cuda {
namespace {

__device__ float clipped(float delta, float largest) {
    const float sign = static_cast<float>((delta > 0.0f) - (delta < 0.0f));
    return sign * fminf(fabsf(delta), largest);
}

__global__ void update_param_kernel(Moments param, MomentsDelta delta,
                                    MatrixLayout layout, float cap_factor,
                                    float var_factor) {
    for_each_element(layout, [&](int, int i) {
        const float largest = sqrtf(param.var[i]) / cap_factor;
        param.mu[i] += clipped(delta.dmu[i], largest);
        float var = param.var[i] + clipped(delta.dvar[i], largest);
        if (var <= 0.0f) {
            var = kVarFloor;
        }
        param.var[i] = var * var_factor;
    });
}

}  // namespace

void update_param(const Moments& param, const MomentsDelta& delta,
                  float cap_factor, float var_factor, Stream stream) {
    const MatrixLayout layout =
        row_vector(static_cast<int>(param.shape.size()));
    update_param_kernel<<<elementwise_blocks(layout), kElementwiseThreads, 0,
                          stream>>>(param, delta, layout, cap_factor,
                                    var_factor);
    check_cuda(cudaGetLastError(), "update_param");
}

}  // namespace stealth::kern::cuda
