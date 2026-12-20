#include "stealth/update.h"

#include <string>

namespace stealth::update {

float default_cap_factor(size_t batch_size) {
    if (batch_size == 1) {
        return 0.1f;
    }
    return batch_size < 256 ? 2.0f : 3.0f;
}

float VarDecay::next_factor() {
    if (tau <= 0.0f) {
        return 1.0f;
    }
    const float n = static_cast<float>(num_steps);
    if (tau / (tau + n) <= min_gain) {
        return 1.0f;
    }
    num_steps++;
    return (tau + n) / (tau + n + 1.0f);
}

bool has_var_decay(const Param& param) {
    const std::string suffix = "bias";
    return param.name.size() < suffix.size() ||
           param.name.compare(param.name.size() - suffix.size(), suffix.size(),
                              suffix) != 0;
}

void step(Ctx& ctx, Param& param, float cap_factor, float var_factor) {
    kern::update_param(ctx.provider, param.value.as_moments(),
                       param.delta.as_delta(), cap_factor, var_factor,
                       ctx.stream);
}

}  // namespace stealth::update
