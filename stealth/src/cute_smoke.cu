#include <cute/layout.hpp>

#include "stealth/cuda_check.h"
#include "stealth/cute_smoke.h"

namespace stealth {
namespace {

__global__ void layout_size_kernel(int* out) {
    using namespace cute;
    *out = size(Layout<Shape<_4, _8>>{});
}

}  // namespace

int cute_smoke() {
    int* out_dev = nullptr;
    check_cuda(cudaMalloc(&out_dev, sizeof(int)), "cute_smoke");
    layout_size_kernel<<<1, 1>>>(out_dev);
    int out = 0;
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaMemcpy(&out, out_dev, sizeof(int), cudaMemcpyDeviceToHost);
    }
    cudaFree(out_dev);
    check_cuda(err, "cute_smoke");
    return out;
}

}  // namespace stealth
