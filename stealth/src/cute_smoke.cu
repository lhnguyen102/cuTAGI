#include <cuda_runtime.h>

#include <cute/layout.hpp>
#include <stdexcept>
#include <string>

#include "stealth/cute_smoke.h"

namespace stealth {
namespace {

__global__ void layout_size_kernel(int* out) {
    using namespace cute;
    *out = size(Layout<Shape<_4, _8>>{});
}

// Throws instead of exiting (as legacy CHECK_CUDA_ERROR does) so Python gets a
// RuntimeError.
void check(cudaError_t err) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cute_smoke: ") +
                                 cudaGetErrorString(err));
    }
}

}  // namespace

int cute_smoke() {
    int* out_dev = nullptr;
    check(cudaMalloc(&out_dev, sizeof(int)));
    layout_size_kernel<<<1, 1>>>(out_dev);
    int out = 0;
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaMemcpy(&out, out_dev, sizeof(int), cudaMemcpyDeviceToHost);
    }
    cudaFree(out_dev);
    check(err);
    return out;
}

}  // namespace stealth
