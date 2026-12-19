#include "stealth/workspace.h"

#include "stealth/cuda_check.h"

namespace stealth {

Workspace::~Workspace() { cudaFree(data_); }

float* Workspace::reserve(size_t num_floats) {
    if (num_floats > capacity_) {
        // cudaFree waits for kernels that still use the old buffer.
        check_cuda(cudaFree(data_), "Workspace: cudaFree");
        data_ = nullptr;
        capacity_ = 0;
        check_cuda(cudaMalloc(&data_, num_floats * sizeof(float)),
                   "Workspace: cudaMalloc");
        capacity_ = num_floats;
    }
    return data_;
}

}  // namespace stealth
