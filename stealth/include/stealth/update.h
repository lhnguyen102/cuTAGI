#pragma once

#include <cstddef>

#include "stealth/layer.h"

// The parameter step after backward, as legacy Sequential::step.
namespace stealth::update {

// Legacy's cap factor when none is set: 0.1 for one sample, 2 below 256, 3
// from 256 on.
float default_cap_factor(size_t batch_size);

// Posterior variance decay var(n) = var(0) / (1 + n / tau) over the steps n,
// frozen once tau / (tau + n) <= min_gain. Off when tau is 0.
struct VarDecay {
    float tau = 0.0f;
    float min_gain = 0.0f;
    int num_steps = 0;

    // The factor of the next step's variance. Advances num_steps while the
    // decay runs.
    float next_factor();
};

// Legacy decays the variance of the weights, not of the biases.
bool has_var_decay(const Param& param);

// kern::update_param on the parameter and its delta.
void step(Ctx& ctx, Param& param, float cap_factor, float var_factor);

}  // namespace stealth::update
