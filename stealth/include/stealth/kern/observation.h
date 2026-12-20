#pragma once

#include "stealth/moments.h"
#include "stealth/stream.h"

// The delta of a net's output from an observation of it (design 5.7). The
// inputs are arrays in the memory of the adapter, one float per element of
// out. An element whose delta is not finite, or whose observation is NaN,
// gets 0.
namespace stealth::kern {

// observe_gaussian: y ~ N(out, var_obs)
//   dmu = (y - mu) / (var + var_obs), dvar = -1 / (var + var_obs)
// observe_from_grad: grad = d log p(y | out) / d mu, fisher >= 0 its Fisher
// information
//   dmu = grad / (1 + fisher var), dvar = -fisher / (1 + fisher var)
// observe_heteroscedastic: out holds (mean, noise variance) pairs, y one
// float per pair; y ~ N(mean, noise variance), the noise variance learned
// too (AGVI); an infinite y gives 0 too
namespace cpu {
void observe_gaussian(const Moments& out, const float* y, const float* var_obs,
                      const MomentsDelta& dout);
void observe_from_grad(const Moments& out, const float* grad,
                       const float* fisher, const MomentsDelta& dout);
void observe_heteroscedastic(const Moments& out, const float* y,
                             const MomentsDelta& dout);
}  // namespace cpu

namespace cuda {
void observe_gaussian(const Moments& out, const float* y, const float* var_obs,
                      const MomentsDelta& dout, Stream stream);
void observe_from_grad(const Moments& out, const float* grad,
                       const float* fisher, const MomentsDelta& dout,
                       Stream stream);
void observe_heteroscedastic(const Moments& out, const float* y,
                             const MomentsDelta& dout, Stream stream);
}  // namespace cuda

}  // namespace stealth::kern
