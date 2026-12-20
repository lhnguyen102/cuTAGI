#pragma once

#include <cmath>
#include <cstddef>

#include "stealth/kern/elementwise.h"

#ifdef __CUDACC__
#define STEALTH_HOST_DEVICE __host__ __device__
#else
#define STEALTH_HOST_DEVICE
#endif

// The activation formulas, shared by kern::cpu and kern::cuda.
namespace stealth::kern {

struct ActAt {
    float mu;
    float var;
    float jcb;
};

// Legacy keeps the mean of MixtureReLU, the variance of the three mixture acts
// and the mean of each Remax output before its row is normalized at or above
// this.
inline constexpr float kMixtureFloor = 1e-6f;

STEALTH_HOST_DEVICE inline float normal_cdf(float x) {
    return 0.5f * erfcf(-x * 0.70710678f);
}

STEALTH_HOST_DEVICE inline float normal_pdf(float x) {
    return 0.39894228f * expf(-0.5f * x * x);
}

STEALTH_HOST_DEVICE inline ActAt linearized(float mu, float jcb, float var) {
    return {mu, jcb * var * jcb, jcb};
}

// normal_cdf(-20) and normal_pdf(20) are 0 in float32, so a standardized
// bound beyond +-20 gives the same moments as one at +-20. Capping it keeps
// the terms finite when var is 0 or denormal.
STEALTH_HOST_DEVICE inline float cap_tail(float t) {
    return fminf(fmaxf(t, -20.0f), 20.0f);
}

// Moments of clamp(z, lo, hi), z ~ N(mu, var), hi = INFINITY for no upper
// bound. jcb = Cov(z, clamp) / var = P(lo < z < hi).
//
// With t = (z - mu) / std_dev: clamp = mu + std_dev c, c = clamp(t, a, b). The
// moments of c are taken about k = clamp(0, a, b), i.e. about the point
// clamp(mu, lo, hi). Where the output saturates, c - k is near 0, so
// E[(c - k)^2] - E[c - k]^2 does not cancel as E[a^2] - E[a]^2 would.
STEALTH_HOST_DEVICE inline ActAt clamped_normal(float mu, float var, float lo,
                                                float hi) {
    const float std_dev = sqrtf(var);
    const float a = cap_tail((lo - mu) / std_dev);
    const float b = cap_tail((hi - mu) / std_dev);
    const float k = fminf(fmaxf(0.0f, a), b);
    const float inside = a > 0.0f ? normal_cdf(-a) - normal_cdf(-b)
                                  : normal_cdf(b) - normal_cdf(a);

    // E[c - k] and E[(c - k)^2]: the parts below a and inside (a, b), then
    // the part above b.
    const float pdf_a = normal_pdf(a);
    float first = (a - k) * normal_cdf(a) + pdf_a - k * inside;
    float second = (a - k) * (a - k) * normal_cdf(a) + (a - 2.0f * k) * pdf_a +
                   (1.0f + k * k) * inside;
    if (hi < INFINITY) {
        const float pdf_b = normal_pdf(b);
        const float above = normal_cdf(-b);
        first += (b - k) * above - pdf_b;
        second += (b - k) * (b - k) * above - (b - 2.0f * k) * pdf_b;
    }
    return {fminf(fmaxf(mu, lo), hi) + std_dev * first,
            var * (second - first * first), inside};
}

// index: of the element in the row-major buffer; only EvenExp reads it.
STEALTH_HOST_DEVICE inline ActAt act_at(Act act, float mu, float var,
                                        size_t index) {
    switch (act) {
        case Act::kReLU:
            return mu > 0.0f ? linearized(mu, 1.0f, var)
                             : linearized(0.0f, 0.0f, var);
        case Act::kLeakyReLU:
            return mu > 0.0f
                       ? linearized(mu, 1.0f, var)
                       : linearized(kLeakyReLUSlope * mu, kLeakyReLUSlope, var);
        case Act::kSigmoid: {
            const float s = 1.0f / (1.0f + expf(-mu));
            return linearized(s, s * (1.0f - s), var);
        }
        case Act::kTanh: {
            const float t = tanhf(mu);
            return linearized(t, 1.0f - t * t, var);
        }
        case Act::kSoftplus:
            // log1pf keeps the precision of small outputs that log(1 + e^x)
            // loses below x = -5.
            return linearized(log1pf(expf(mu)), 1.0f / (1.0f + expf(-mu)), var);
        case Act::kMixtureReLU: {
            const ActAt at = clamped_normal(mu, var, 0.0f, INFINITY);
            return {fmaxf(at.mu, kMixtureFloor), fmaxf(at.var, kMixtureFloor),
                    at.jcb};
        }
        case Act::kMixtureSigmoid: {
            // (clamp(z, -1, 1) + 1) / 2 = clamp((z + 1) / 2, 0, 1)
            const ActAt at =
                clamped_normal(0.5f * mu + 0.5f, 0.25f * var, 0.0f, 1.0f);
            return {at.mu, fmaxf(at.var, kMixtureFloor), 0.5f * at.jcb};
        }
        case Act::kMixtureTanh: {
            const ActAt at = clamped_normal(mu, var, -1.0f, 1.0f);
            return {at.mu, fmaxf(at.var, kMixtureFloor), at.jcb};
        }
        case Act::kEvenExp: {
            if (index % 2 == 0) return {mu, var, 1.0f};
            // log-normal; expm1f keeps the precision that e^var - 1 loses
            // for small var.
            const float mean = expf(mu + 0.5f * var);
            return {mean, expf(2.0f * mu + var) * expm1f(var), mean};
        }
    }
    return {0.0f, 0.0f, 0.0f};
}

}  // namespace stealth::kern
