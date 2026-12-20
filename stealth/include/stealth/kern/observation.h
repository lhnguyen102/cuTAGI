#pragma once

#include "stealth/moments.h"
#include "stealth/stream.h"

// The delta of a net's output from an observation of it (design 5.7). The
// inputs are arrays in the memory of the adapter, one float per element of
// out. An element whose delta is not finite, or whose observation is NaN,
// gets 0.
namespace stealth::kern {

inline constexpr int kMaxHrcLevels = 24;

// The binary tree of a hierarchical softmax over num_classes, as legacy
// class_to_obs builds it. Class r walks num_levels = ceil(log2 num_classes)
// units, one per level; the unit at a level is
// first_unit[level] + (r >> (num_levels - level)), 1-based, and is observed at
// -1 where bit `level` of r, counted from the most significant of num_levels
// bits, is 1, else at +1. num_units, the largest unit id, is the width of the
// output.
struct HrcTree {
    int num_classes;
    int num_levels;
    int num_units;
    int first_unit[kMaxHrcLevels];
};

// observe_gaussian: y ~ N(out, var_obs)
//   dmu = (y - mu) / (var + var_obs), dvar = -1 / (var + var_obs)
// observe_from_grad: grad = d log p(y | out) / d mu, fisher >= 0 its Fisher
// information
//   dmu = grad / (1 + fisher var), dvar = -fisher / (1 + fisher var)
// observe_heteroscedastic: out holds (mean, noise variance) pairs, y one
// float per pair; y ~ N(mean, noise variance), the noise variance learned
// too (AGVI); an infinite y gives 0 too
// observe_hrc: out holds num_units per token, labels one class per token, as
// exact floats, var_obs num_levels per token; observe_gaussian of each label's
// path units at their +1 / -1, every other unit 0
namespace cpu {
void observe_gaussian(const Moments& out, const float* y, const float* var_obs,
                      const MomentsDelta& dout);
void observe_from_grad(const Moments& out, const float* grad,
                       const float* fisher, const MomentsDelta& dout);
void observe_heteroscedastic(const Moments& out, const float* y,
                             const MomentsDelta& dout);
void observe_hrc(const Moments& out, const HrcTree& tree, const float* labels,
                 const float* var_obs, const MomentsDelta& dout);
}  // namespace cpu

namespace cuda {
void observe_gaussian(const Moments& out, const float* y, const float* var_obs,
                      const MomentsDelta& dout, Stream stream);
void observe_from_grad(const Moments& out, const float* grad,
                       const float* fisher, const MomentsDelta& dout,
                       Stream stream);
void observe_heteroscedastic(const Moments& out, const float* y,
                             const MomentsDelta& dout, Stream stream);
void observe_hrc(const Moments& out, const HrcTree& tree, const float* labels,
                 const float* var_obs, const MomentsDelta& dout, Stream stream);
}  // namespace cuda

}  // namespace stealth::kern
