#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace stealth {

// Throws instead of exiting (as legacy CHECK_CUDA_ERROR does) so Python gets a
// RuntimeError.
inline void check_cuda(cudaError_t err, const char* caller) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(caller) + ": " +
                                 cudaGetErrorString(err));
    }
}

}  // namespace stealth
