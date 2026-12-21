#pragma once

#include <pybind11/numpy.h>

#include <algorithm>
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

inline Shape shape_from(const std::vector<int>& dims) {
    Shape shape{static_cast<int>(dims.size()), {}};
    if (shape.rank < 1 || shape.rank > 4) {
        throw std::invalid_argument("expected an array with 1 to 4 dimensions");
    }
    std::copy(dims.begin(), dims.end(), shape.dims);
    return shape;
}

inline Shape shape_of(const Array& x) {
    return shape_from(std::vector<int>(x.shape(), x.shape() + x.ndim()));
}

inline HostTensor host_tensor(const Array& x) {
    return {shape_of(x), std::vector<float>(x.data(), x.data() + x.size())};
}

inline std::pair<Array, Array> to_numpy(kern::Provider provider,
                                        const Moments& x) {
    const std::vector<int> dims(x.shape.dims, x.shape.dims + x.shape.rank);
    Array mu(dims);
    Array var(dims);
    copy_to_host(provider, mu.mutable_data(), var.mutable_data(), x);
    return {mu, var};
}

inline std::pair<Array, Array> to_numpy(const MomentsBuffer& x) {
    return to_numpy(x.provider(), x.as_moments());
}

}  // namespace stealth
