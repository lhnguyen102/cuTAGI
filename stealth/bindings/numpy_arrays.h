#pragma once

#include <pybind11/numpy.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "stealth/buffer.h"
#include "stealth/kern/provider.h"
#include "stealth/moments.h"

namespace stealth {

using Array = pybind11::array_t<float, pybind11::array::c_style |
                                           pybind11::array::forcecast>;

inline kern::Provider provider_for(const std::string& device) {
    if (device != "cpu" && device != "cuda") {
        throw std::invalid_argument("device is cpu or cuda, not " + device);
    }
    return device == "cuda" ? kern::Provider::kCuda : kern::Provider::kCpu;
}

inline Shape shape_of(const Array& x) {
    Shape shape{static_cast<int>(x.ndim()), {}};
    if (shape.rank < 1 || shape.rank > 4) {
        throw std::invalid_argument("expected an array with 1 to 4 dimensions");
    }
    for (int i = 0; i < shape.rank; i++) {
        shape.dims[i] = static_cast<int>(x.shape(i));
    }
    return shape;
}

inline HostTensor host_tensor(const Array& x) {
    return {shape_of(x), std::vector<float>(x.data(), x.data() + x.size())};
}

inline std::pair<Array, Array> to_numpy(const MomentsBuffer& x) {
    const Shape& shape = x.shape();
    const std::vector<int> dims(shape.dims, shape.dims + shape.rank);
    Array mu(dims);
    Array var(dims);
    x.copy_to_host(mu.mutable_data(), var.mutable_data());
    return {mu, var};
}

}  // namespace stealth
