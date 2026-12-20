#pragma once

#include "stealth/moments.h"
#include "stealth/stream.h"

// Activations of each row: the last dimension of the tensor. Every output
// depends on every input of its row. Backward applies the expected Jacobian
// of the row, J_ij = E[d out_i / d in_j] = (delta_ij - mu_out_i) rho_j:
//   dmu_in_j  = rho_j (dmu_out_j - sum_i mu_out_i dmu_out_i)
//   dvar_in_j = rho_j^2 ((1 - 2 mu_out_j) dvar_out_j
//                        + sum_i mu_out_i^2 dvar_out_i)
// (Goulet, Nguyen and Florensa-Montilla 2026, "Low-rank Stein Jacobians for
// normalization layers", eq. 4, 5, 7).
namespace stealth::kern {

enum class RowAct {
    // exp(z) / sum exp(z) linearized at the mean, var = (p (1 - p))^2
    // (var_z + var_z at the row's largest mu). rho = mu_out.
    kSoftmax,
    // M = MixtureReLU(z), M / sum M with M and sum M log-normal.
    // rho = P(z > 0) / E[sum M].
    kRemax,
    // E = exp(z), E / sum E with E and sum E log-normal, not normalized.
    // rho = mu_out.
    kClosedFormSoftmax,
};

namespace cpu {
// rho: one float per element of in, written for row_act_bwd.
void row_act_fwd(RowAct act, const Moments& in, const Moments& out, float* rho);
void row_act_bwd(const MomentsDelta& dout, const float* mu_out,
                 const float* rho, const MomentsDelta& din);
}  // namespace cpu

namespace cuda {
void row_act_fwd(RowAct act, const Moments& in, const Moments& out, float* rho,
                 Stream stream);
void row_act_bwd(const MomentsDelta& dout, const float* mu_out,
                 const float* rho, const MomentsDelta& din, Stream stream);
}  // namespace cuda

}  // namespace stealth::kern
