#pragma once

#include "stealth/kern/moment_gemm.h"

namespace stealth::kern {

enum class Provider { kCpu, kCuda };

// cfg and workspace are for kCuda; kCpu has one method and needs no
// temporaries.
inline void moment_gemm_fwd(Provider provider, MomentsView a, MomentsView b,
                            MomentsView z, GemmEpi epi, const Cfg& cfg,
                            Workspace& workspace) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_fwd(a, b, z, epi, cfg, workspace)
        : cpu::moment_gemm_fwd(a, b, z, epi);
}

inline void moment_gemm_bwd_in(Provider provider, MomentsDeltaView dz,
                               MomentsView b, MomentsDeltaView da,
                               const Cfg& cfg, Workspace& workspace) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_bwd_in(dz, b, da, cfg, workspace)
        : cpu::moment_gemm_bwd_in(dz, b, da);
}

inline void moment_gemm_bwd_par(Provider provider, MomentsView a,
                                MomentsDeltaView dz, MomentsView b,
                                MomentsDeltaView db, const Cfg& cfg,
                                Workspace& workspace) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_bwd_par(a, dz, b, db, cfg, workspace)
        : cpu::moment_gemm_bwd_par(a, dz, b, db);
}

}  // namespace stealth::kern
