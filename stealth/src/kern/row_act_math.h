#pragma once

#include <cmath>

#include "act_math.h"
#include "stealth/kern/reduce.h"

// The formulas of the row acts for one element, given sums over its row.
// Shared by kern::cpu and kern::cuda, which differ in how they sum a row.
namespace stealth::kern {

struct RowActAt {
    float mu;
    float var;
    float rho;
};

// Legacy CUDA keeps the ClosedFormSoftmax mean in [floor, 1] and its variance
// at or above the floor.
inline constexpr float kClosedFormSoftmaxFloor = 1e-5f;

// Mean and variance of log X for a log-normal X of mean mu, variance var.
struct LogMoments {
    float mu;
    float var;
};

STEALTH_HOST_DEVICE inline LogMoments log_moments(float mu, float var) {
    const float var_log = log1pf(var / (mu * mu));
    return {logf(mu) - 0.5f * var_log, var_log};
}

// Of the element where the row's mu is largest, the first one on ties.
struct SoftmaxRow {
    float mu_max;
    float var_max;
    float sum_exp;  // sum of exp(mu - mu_max)
};

STEALTH_HOST_DEVICE inline RowActAt softmax_at(float mu, float var,
                                               const SoftmaxRow& row) {
    const float p = expf(mu - row.mu_max) / row.sum_exp;
    const float slope = p * (1.0f - p);
    return {p, slope * (var + row.var_max) * slope, p};
}

STEALTH_HOST_DEVICE inline ActAt mixture_relu_at(float mu, float var) {
    return act_at(Act::kMixtureReLU, mu, var, 0);
}

// A sum over the row taken as log-normal: of M = MixtureReLU(z) (Remax), of
// E = exp(z) (ClosedFormSoftmax).
struct LogNormalSum {
    float mu_sum;
    LogMoments log_sum;
};

STEALTH_HOST_DEVICE inline LogNormalSum log_normal_sum(float mu_sum,
                                                       float var_sum) {
    return {mu_sum, log_moments(mu_sum, var_sum)};
}

// M / sum M before the row is normalized: its mean is divided by the row sum
// of these means.
STEALTH_HOST_DEVICE inline RowActAt remax_unnormalized(
    float mu, float var, const LogNormalSum& row) {
    const ActAt m = mixture_relu_at(mu, var);
    const LogMoments log_m = log_moments(m.mu, m.var);
    const float cov_log_m_sum = log1pf(m.var / (row.mu_sum * m.mu));
    const float var_log_a = log_m.var + row.log_sum.var - 2.0f * cov_log_m_sum;
    const float mu_a = expf(log_m.mu - row.log_sum.mu + 0.5f * var_log_a);
    return {fmaxf(mu_a, kMixtureFloor), expm1f(var_log_a), m.jcb / row.mu_sum};
}

STEALTH_HOST_DEVICE inline RowActAt remax_at(float mu, float var,
                                             const LogNormalSum& row,
                                             float sum_mu_a) {
    const RowActAt a = remax_unnormalized(mu, var, row);
    const float p = a.mu / sum_mu_a;
    return {p, fminf(a.var * p * p, p * (1.0f - p)), a.rho};
}

// Moments of the log-normal exp(z), z ~ N(mu, var).
struct ExpMoments {
    float mu;
    float var;
};

STEALTH_HOST_DEVICE inline ExpMoments exp_moments(float mu, float var) {
    return {expf(mu + 0.5f * var), expf(2.0f * mu + var) * expm1f(var)};
}

STEALTH_HOST_DEVICE inline RowActAt closed_form_softmax_at(
    float mu, float var, const LogNormalSum& row) {
    const ExpMoments e = exp_moments(mu, var);
    const float cov_log_e_sum = log1pf(e.var / (row.mu_sum * e.mu));
    const float var_log_a = var + row.log_sum.var - 2.0f * cov_log_e_sum;
    // fmaxf returns the floor for a NaN mean or variance, as legacy CUDA.
    const float mu_a = fminf(fmaxf(expf(mu - row.log_sum.mu + 0.5f * var_log_a),
                                   kClosedFormSoftmaxFloor),
                             1.0f);
    const float var_a =
        fmaxf(expm1f(var_log_a) * mu_a * mu_a, kClosedFormSoftmaxFloor);
    return {mu_a, var_a, mu_a};
}

// The input delta of one element; sum_mu_dmu = sum_i mu_out_i dmu_out_i and
// sum_mu2_dvar = sum_i mu_out_i^2 dvar_out_i over its row.
struct RowDelta {
    float dmu;
    float dvar;
};

STEALTH_HOST_DEVICE inline RowDelta row_delta_at(float dmu, float dvar,
                                                 float mu_out, float rho,
                                                 float sum_mu_dmu,
                                                 float sum_mu2_dvar) {
    // sum_i J_ij^2 dvar_i <= 0 for dvar <= 0; the bracket is positive only by
    // rounding, and a positive delta would raise the input variance.
    const float bracket =
        fminf((1.0f - 2.0f * mu_out) * dvar + sum_mu2_dvar, 0.0f);
    return {rho * (dmu - sum_mu_dmu), rho * rho * bracket};
}

}  // namespace stealth::kern
