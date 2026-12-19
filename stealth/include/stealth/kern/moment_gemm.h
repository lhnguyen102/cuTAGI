#pragma once

#include "stealth/moments_view.h"

// Z = A B with independent Gaussian A (M, K) and B (K, N).
namespace stealth::kern {

// Both null when the layer has no bias.
struct GemmEpi {
    const float* bias_mu = nullptr;   // (N,)
    const float* bias_var = nullptr;  // (N,)
};

namespace cpu {

void moment_gemm_fwd(MomentsView a, MomentsView b, MomentsView z, GemmEpi epi);

// dmu_a = dmu_z mu_b^T, dvar_a = dvar_z (mu_b^2)^T. Reads only the mean of B.
void moment_gemm_bwd_in(MomentsDeltaView dz, MomentsView b,
                        MomentsDeltaView da);

// dmu_b = var_b * (mu_a^T dmu_z), dvar_b = var_b^2 * ((mu_a^2)^T dvar_z).
// Reads only the mean of A and the variance of B.
void moment_gemm_bwd_par(MomentsView a, MomentsDeltaView dz, MomentsView b,
                         MomentsDeltaView db);

}  // namespace cpu

// Same contracts as cpu::, on device pointers and the default stream. The call
// returns before the kernel finishes.
namespace cuda {

void moment_gemm_fwd(MomentsView a, MomentsView b, MomentsView z, GemmEpi epi);

void moment_gemm_bwd_in(MomentsDeltaView dz, MomentsView b,
                        MomentsDeltaView da);

void moment_gemm_bwd_par(MomentsView a, MomentsDeltaView dz, MomentsView b,
                         MomentsDeltaView db);

}  // namespace cuda
}  // namespace stealth::kern
