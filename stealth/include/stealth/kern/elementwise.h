#pragma once

#include "stealth/moments.h"
#include "stealth/stream.h"

// Activations that act on each element alone, linearized at the mean:
//   mu_out = f(mu_in), jcb = f'(mu_in), var_out = jcb^2 var_in
// Backward applies the same jcb:
//   dmu_in = jcb dmu_out, dvar_in = jcb^2 dvar_out
namespace stealth::kern {

enum class Act { kReLU, kLeakyReLU, kSigmoid, kTanh, kSoftplus };

// The slope of LeakyReLU below 0, fixed as in legacy.
inline constexpr float kLeakyReLUSlope = 0.1f;

namespace cpu {
// jcb: one float per element of in, written for act_bwd.
void act_fwd(Act act, const Moments& in, const Moments& out, float* jcb);
void act_bwd(const MomentsDelta& dout, const float* jcb,
             const MomentsDelta& din);
}  // namespace cpu

namespace cuda {
void act_fwd(Act act, const Moments& in, const Moments& out, float* jcb,
             Stream stream);
void act_bwd(const MomentsDelta& dout, const float* jcb,
             const MomentsDelta& din, Stream stream);
}  // namespace cuda

}  // namespace stealth::kern
