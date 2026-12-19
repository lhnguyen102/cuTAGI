#pragma once

#include "stealth/kern/moment_gemm.h"

namespace stealth::kern {

enum class Provider { kCpu, kCuda };

inline void moment_gemm_fwd(Provider provider, MomentsView a, MomentsView b,
                            MomentsView z, GemmEpi epi) {
    provider == Provider::kCuda ? cuda::moment_gemm_fwd(a, b, z, epi)
                                : cpu::moment_gemm_fwd(a, b, z, epi);
}

inline void moment_gemm_bwd_in(Provider provider, MomentsDeltaView dz,
                               MomentsView b, MomentsDeltaView da) {
    provider == Provider::kCuda ? cuda::moment_gemm_bwd_in(dz, b, da)
                                : cpu::moment_gemm_bwd_in(dz, b, da);
}

inline void moment_gemm_bwd_par(Provider provider, MomentsView a,
                                MomentsDeltaView dz, MomentsView b,
                                MomentsDeltaView db) {
    provider == Provider::kCuda ? cuda::moment_gemm_bwd_par(a, dz, b, db)
                                : cpu::moment_gemm_bwd_par(a, dz, b, db);
}

}  // namespace stealth::kern
