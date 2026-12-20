#pragma once

#include "stealth/moments_view.h"
#include "stealth/stream.h"
#include "stealth/workspace.h"

// Z = A B with independent Gaussian A (M, K) and B (K, N).
namespace stealth::kern {

// Both null when the layer has no bias.
struct GemmEpi {
    const float* bias_mu = nullptr;   // (N,)
    const float* bias_var = nullptr;  // (N,)
};

// How kern::cuda computes a contraction. The formula is the same for all, so
// results differ by rounding only.
struct Cfg {
    // One thread block computes tile_rows x tile_cols outputs and loads the
    // summed index in steps of tile_depth.
    int tile_rows = 128;
    int tile_cols = 64;
    int tile_depth = 8;
    // Parts of the sum computed by separate blocks, then added in part order.
    int split_k = 1;
    // One cuBLAS call per matrix product instead of the CuTe kernel.
    bool use_cublas = false;
};

inline constexpr Cfg kCublasCfg{0, 0, 0, 1, true};

namespace cpu {

void moment_gemm_fwd(MomentsView a, MomentsView b, MomentsView z, GemmEpi epi);

// dmu_a = dmu_z mu_b^T, dvar_a = dvar_z (mu_b^2)^T. Reads only the mean of B.
void moment_gemm_bwd_in(MomentsDeltaView dz, MomentsView b,
                        MomentsDeltaView da);

// dmu_b = var_b * (mu_a^T dmu_z), dvar_b = var_b^2 * ((mu_a^2)^T dvar_z).
// Reads only the mean of A and the variance of B.
void moment_gemm_bwd_par(MomentsView a, MomentsDeltaView dz, MomentsView b,
                         MomentsDeltaView db);

// Delta of the bias of GemmEpi, which is a B whose A is 1 with zero variance:
// dmu = bias_var * (sum over rows of dmu_z), dvar = bias_var^2 * (... dvar_z).
void moment_gemm_bwd_bias(MomentsDeltaView dz, const float* bias_var,
                          const MomentsDelta& dbias);

}  // namespace cpu

// Same contracts as cpu::, on device pointers. The call returns before the
// kernel finishes. cfg is one of tune::kMomentGemmCfgs.
namespace cuda {

void moment_gemm_fwd(MomentsView a, MomentsView b, MomentsView z, GemmEpi epi,
                     const Cfg& cfg, Workspace& workspace, Stream stream);

void moment_gemm_bwd_in(MomentsDeltaView dz, MomentsView b, MomentsDeltaView da,
                        const Cfg& cfg, Workspace& workspace, Stream stream);

void moment_gemm_bwd_par(MomentsView a, MomentsDeltaView dz, MomentsView b,
                         MomentsDeltaView db, const Cfg& cfg,
                         Workspace& workspace, Stream stream);

void moment_gemm_bwd_bias(MomentsDeltaView dz, const float* bias_var,
                          const MomentsDelta& dbias, Stream stream);

}  // namespace cuda
}  // namespace stealth::kern
