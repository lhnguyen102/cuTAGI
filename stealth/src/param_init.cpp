#include "stealth/param_init.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace stealth {
namespace {

std::mt19937& generator() {
    static std::mt19937 generator(std::random_device{}());
    return generator;
}

}  // namespace

void manual_seed(int seed) { generator().seed(seed); }

float init_scale(const std::string& init_method, int fan_in, int fan_out) {
    if (init_method == "He" || init_method == "he") {
        return std::sqrt(1.0f / fan_in);
    }
    if (init_method == "Xavier" || init_method == "xavier") {
        return std::sqrt(2.0f / (static_cast<float>(fan_in) + fan_out));
    }
    throw std::invalid_argument("init_method is He or Xavier, not " +
                                init_method);
}

MomentsBuffer gaussian_init(const Shape& shape, float scale, float gain) {
    MomentsBuffer buffer(kern::Provider::kCpu, shape);
    const Moments x = buffer.as_moments();
    std::normal_distribution<float> normal(0.0f, scale);
    std::generate_n(x.mu, shape.size(), [&] { return normal(generator()); });
    std::fill_n(x.var, shape.size(), (gain * scale) * (gain * scale));
    return buffer;
}

}  // namespace stealth
