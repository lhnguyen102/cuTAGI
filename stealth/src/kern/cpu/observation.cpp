#include "stealth/kern/observation.h"

#include <algorithm>

#include "../observation_math.h"

namespace stealth::kern::cpu {
namespace {

template <class DeltaAtFn>
void observe_each(const MomentsDelta& dout, const DeltaAtFn& delta_at) {
    for (size_t i = 0; i < dout.shape.size(); i++) {
        const DeltaAt at = delta_at(i);
        dout.dmu[i] = at.dmu;
        dout.dvar[i] = at.dvar;
    }
}

}  // namespace

void observe_gaussian(const Moments& out, const float* y, const float* var_obs,
                      const MomentsDelta& dout) {
    observe_each(dout, [&](size_t i) {
        return gaussian_at(out.mu[i], out.var[i], y[i], var_obs[i]);
    });
}

void observe_from_grad(const Moments& out, const float* grad,
                       const float* fisher, const MomentsDelta& dout) {
    observe_each(dout, [&](size_t i) {
        return from_grad_at(out.var[i], grad[i], fisher[i]);
    });
}

void observe_heteroscedastic(const Moments& out, const float* y,
                             const MomentsDelta& dout) {
    for (size_t pair = 0; pair < out.shape.size() / 2; pair++) {
        const size_t i = 2 * pair;
        const HeteroscedasticAt at = heteroscedastic_at(
            out.mu[i], out.var[i], out.mu[i + 1], out.var[i + 1], y[pair]);
        dout.dmu[i] = at.mean.dmu;
        dout.dvar[i] = at.mean.dvar;
        dout.dmu[i + 1] = at.noise.dmu;
        dout.dvar[i + 1] = at.noise.dvar;
    }
}

void observe_hrc(const Moments& out, const HrcTree& tree, const float* labels,
                 const float* var_obs, const MomentsDelta& dout) {
    std::fill_n(dout.dmu, dout.shape.size(), 0.0f);
    std::fill_n(dout.dvar, dout.shape.size(), 0.0f);
    const size_t num_tokens = out.shape.size() / tree.num_units;
    for (size_t token = 0; token < num_tokens; token++) {
        for (int level = 0; level < tree.num_levels; level++) {
            observe_hrc_at(out, tree, labels, var_obs, dout, token, level);
        }
    }
}

}  // namespace stealth::kern::cpu
