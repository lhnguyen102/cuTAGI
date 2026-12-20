#pragma once

#include "stealth/kern/moment_gemm.h"
#include "stealth/kern/update.h"

namespace stealth::kern {

enum class Provider { kCpu, kCuda };

// cfg, workspace and stream are for kCuda: kCpu has one method, needs no
// temporaries and returns when done.
inline void moment_gemm_fwd(Provider provider, MomentsView a, MomentsView b,
                            MomentsView z, GemmEpi epi, const Cfg& cfg,
                            Workspace& workspace, Stream stream) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_fwd(a, b, z, epi, cfg, workspace, stream)
        : cpu::moment_gemm_fwd(a, b, z, epi);
}

inline void moment_gemm_bwd_in(Provider provider, MomentsDeltaView dz,
                               MomentsView b, MomentsDeltaView da,
                               const Cfg& cfg, Workspace& workspace,
                               Stream stream) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_bwd_in(dz, b, da, cfg, workspace, stream)
        : cpu::moment_gemm_bwd_in(dz, b, da);
}

inline void moment_gemm_bwd_par(Provider provider, MomentsView a,
                                MomentsDeltaView dz, MomentsView b,
                                MomentsDeltaView db, const Cfg& cfg,
                                Workspace& workspace, Stream stream) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_bwd_par(a, dz, b, db, cfg, workspace, stream)
        : cpu::moment_gemm_bwd_par(a, dz, b, db);
}

inline void moment_gemm_bwd_bias(Provider provider, MomentsDeltaView dz,
                                 const float* bias_var,
                                 const MomentsDelta& dbias, Stream stream) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_bwd_bias(dz, bias_var, dbias, stream)
        : cpu::moment_gemm_bwd_bias(dz, bias_var, dbias);
}

inline void update_param(Provider provider, const Moments& param,
                         const MomentsDelta& delta, float cap_factor,
                         float var_factor, Stream stream) {
    provider == Provider::kCuda
        ? cuda::update_param(param, delta, cap_factor, var_factor, stream)
        : cpu::update_param(param, delta, cap_factor, var_factor);
}

}  // namespace stealth::kern
