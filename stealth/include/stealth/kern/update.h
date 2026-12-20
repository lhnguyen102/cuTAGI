#pragma once

#include "stealth/moments.h"
#include "stealth/stream.h"

// Adds a delta to a parameter, as legacy BaseLayer::update_weights:
//   mu  += sign(dmu)  min(|dmu|,  sqrt(var) / cap_factor)
//   var += sign(dvar) min(|dvar|, sqrt(var) / cap_factor)
// with var before the step on the right. A var <= 0 becomes kVarFloor. Then
// var *= var_factor.
namespace stealth::kern {

inline constexpr float kVarFloor = 1e-5f;

namespace cpu {
void update_param(const Moments& param, const MomentsDelta& delta,
                  float cap_factor, float var_factor);
}  // namespace cpu

namespace cuda {
void update_param(const Moments& param, const MomentsDelta& delta,
                  float cap_factor, float var_factor, Stream stream);
}  // namespace cuda

}  // namespace stealth::kern
