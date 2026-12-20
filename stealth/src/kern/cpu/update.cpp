#include "stealth/kern/update.h"

#include <algorithm>
#include <cmath>

namespace stealth::kern::cpu {
namespace {

float clipped(float delta, float largest) {
    const float sign = static_cast<float>((delta > 0.0f) - (delta < 0.0f));
    return sign * std::min(std::fabs(delta), largest);
}

}  // namespace

void update_param(const Moments& param, const MomentsDelta& delta,
                  float cap_factor, float var_factor) {
    for (size_t i = 0; i < param.shape.size(); i++) {
        const float largest = std::sqrt(param.var[i]) / cap_factor;
        param.mu[i] += clipped(delta.dmu[i], largest);
        float var = param.var[i] + clipped(delta.dvar[i], largest);
        if (var <= 0.0f) {
            var = kVarFloor;
        }
        param.var[i] = var * var_factor;
    }
}

}  // namespace stealth::kern::cpu
