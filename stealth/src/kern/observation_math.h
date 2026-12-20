#pragma once

#include <cmath>

#include "host_device.h"
#include "stealth/kern/observation.h"

// The observation formulas, shared by kern::cpu and kern::cuda. The order of
// the float operations is that of legacy base_output_updater.cpp.
namespace stealth::kern {

struct DeltaAt {
    float dmu;
    float dvar;
};

STEALTH_HOST_DEVICE inline DeltaAt zero_if_not_finite(DeltaAt d) {
    if (!std::isfinite(d.dmu) || !std::isfinite(d.dvar)) {
        return {0.0f, 0.0f};
    }
    return d;
}

STEALTH_HOST_DEVICE inline DeltaAt gaussian_at(float mu, float var, float y,
                                               float var_obs) {
    if (std::isnan(y)) {
        return {0.0f, 0.0f};
    }
    const float gain = 1.0f / (var + var_obs);
    return zero_if_not_finite({gain * (y - mu), -gain});
}

STEALTH_HOST_DEVICE inline DeltaAt from_grad_at(float var, float grad,
                                                float fisher) {
    const float gain = 1.0f / (1.0f + fisher * var);
    return zero_if_not_finite({gain * grad, -gain * fisher});
}

struct HeteroscedasticAt {
    DeltaAt mean;
    DeltaAt noise;
};

// y ~ N(mean, V^2): the noise variance V^2 is a Gaussian output too, updated
// from the posterior of V (AGVI, as legacy compute_delta_z_heteros). An
// infinite y also gives 0, as legacy.
STEALTH_HOST_DEVICE inline HeteroscedasticAt heteroscedastic_at(
    float mu, float var, float mu_noise, float var_noise, float y) {
    if (!std::isfinite(y)) {
        return {{0.0f, 0.0f}, {0.0f, 0.0f}};
    }
    // The prior of V^2, and Cov(y, V) = E[V^2].
    const float mu_v2 = mu_noise;
    const float var_v2 = 3.0f * var_noise + 2.0f * mu_noise * mu_noise;
    const float cov_y_v = mu_v2;
    const float var_sum = var + mu_v2;
    const float gain = 1.0f / var_sum;
    const DeltaAt mean = zero_if_not_finite({gain * (y - mu), -gain});

    const float mu_v_post = cov_y_v / var_sum * (y - mu);
    const float var_v_post = mu_v2 - cov_y_v / var_sum * cov_y_v;
    const float mu_v2_post = mu_v_post * mu_v_post + var_v_post;
    const float var_v2_post = 2.0f * var_v_post * var_v_post +
                              4.0f * var_v_post * mu_v_post * mu_v_post;
    // Kalman gain from V^2 to the noise output.
    const float noise_gain = var_noise / var_v2;
    const float mu_noise_post = mu_noise + noise_gain * (mu_v2_post - mu_v2);
    const float var_noise_post =
        var_noise + noise_gain * noise_gain * (var_v2_post - var_v2);
    const float inv_var_noise = 1.0f / var_noise;
    const DeltaAt noise = zero_if_not_finite(
        {inv_var_noise * (mu_noise_post - mu_noise),
         inv_var_noise * inv_var_noise * (var_noise_post - var_noise)});
    return {mean, noise};
}

STEALTH_HOST_DEVICE inline int hrc_unit_at(const HrcTree& tree, int label,
                                           int level) {
    return tree.first_unit[level] + (label >> (tree.num_levels - level));
}

STEALTH_HOST_DEVICE inline float hrc_obs_at(const HrcTree& tree, int label,
                                            int level) {
    return (label >> (tree.num_levels - 1 - level)) & 1 ? -1.0f : 1.0f;
}

// Writes the delta of the path unit of token's label at level; out holds
// num_units per token, var_obs num_levels.
STEALTH_HOST_DEVICE inline void observe_hrc_at(
    const Moments& out, const HrcTree& tree, const float* labels,
    const float* var_obs, const MomentsDelta& dout, size_t token, int level) {
    const int label = static_cast<int>(labels[token]);
    const size_t i =
        token * tree.num_units + hrc_unit_at(tree, label, level) - 1;
    const DeltaAt at =
        gaussian_at(out.mu[i], out.var[i], hrc_obs_at(tree, label, level),
                    var_obs[token * tree.num_levels + level]);
    dout.dmu[i] = at.dmu;
    dout.dvar[i] = at.dvar;
}

}  // namespace stealth::kern
