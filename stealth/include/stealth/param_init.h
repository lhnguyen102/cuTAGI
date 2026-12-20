#pragma once

#include <string>

#include "stealth/buffer.h"

namespace stealth {

// Seeds every later parameter initialization of this process.
void manual_seed(int seed);

// Standard deviation of the initial weights: "He" or "Xavier".
float init_scale(const std::string& init_method, int fan_in, int fan_out);

// Host moments with mu ~ N(0, scale^2) and var = (gain scale)^2.
MomentsBuffer gaussian_init(const Shape& shape, float scale, float gain);

}  // namespace stealth
