#pragma once

#include "stealth/kern/moment_gemm.h"
#include "stealth/tune/tuner.h"

// The fastest Cfg for one kern::cuda::moment_gemm_* call. For an unknown key
// the kernel is timed on the given inputs. Only the layout of the real output
// is passed: the timed runs write scratch buffers, freed before the return.
namespace stealth::tune {

kern::Cfg pick_moment_gemm_fwd(Tuner& tuner, MomentsView a, MomentsView b,
                               const MatrixLayout& z, kern::GemmEpi epi,
                               Stream stream);

kern::Cfg pick_moment_gemm_bwd_in(Tuner& tuner, MomentsDeltaView dz,
                                  MomentsView b, const MatrixLayout& da,
                                  Stream stream);

kern::Cfg pick_moment_gemm_bwd_par(Tuner& tuner, MomentsView a,
                                   MomentsDeltaView dz, MomentsView b,
                                   const MatrixLayout& db, Stream stream);

}  // namespace stealth::tune
