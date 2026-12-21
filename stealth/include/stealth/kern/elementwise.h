#pragma once

#include <cstddef>

#include "stealth/moments.h"
#include "stealth/stream.h"

// Activations that act on each element alone. ReLU to Softplus are
// linearized at the mean:
//   mu_out = f(mu_in), jcb = f'(mu_in), var_out = jcb^2 var_in
// the mixture acts and EvenExp give the exact moments of f(z),
// z ~ N(mu_in, var_in), and jcb = Cov(z, f(z)) / var_in.
// Backward applies the jcb:
//   dmu_in = jcb dmu_out, dvar_in = jcb^2 dvar_out
namespace stealth::kern {

enum class Act {
    kReLU,
    kLeakyReLU,
    kSigmoid,
    kTanh,
    kSoftplus,
    kMixtureReLU,     // max(z, 0)
    kMixtureSigmoid,  // (clamp(z, -1, 1) + 1) / 2
    kMixtureTanh,     // clamp(z, -1, 1)
    kEvenExp,         // z at an even index of the buffer, exp(z) at an odd one
};

// The slope of LeakyReLU below 0, fixed as in legacy.
inline constexpr float kLeakyReLUSlope = 0.1f;

// The elements that copy visits: an index (i_0, .., i_rank-1) < dims reads
// src at sum i_d src_strides[d] and writes dst at sum i_d dst_strides[d].
struct CopyLayout {
    int rank;
    int dims[4];
    size_t src_strides[4];
    size_t dst_strides[4];

    size_t size() const {
        size_t n = 1;
        for (int d = 0; d < rank; d++) {
            n *= dims[d];
        }
        return n;
    }
};

// Every element of a row-major tensor of this shape to the same place.
inline CopyLayout dense_copy_layout(const Shape& shape) {
    CopyLayout layout{shape.rank, {}, {}, {}};
    size_t stride = 1;
    for (int d = shape.rank - 1; d >= 0; d--) {
        layout.dims[d] = shape.dims[d];
        layout.src_strides[d] = layout.dst_strides[d] = stride;
        stride *= shape.dims[d];
    }
    return layout;
}

// add, mul_const and zero act on out.shape.size() elements; mu and var alike
// except mul_const: out.mu = c in.mu, out.var = c^2 in.var.
namespace cpu {
// jcb: one float per element of in, written for act_bwd.
void act_fwd(Act act, const Moments& in, const Moments& out, float* jcb);
void act_bwd(const MomentsDelta& dout, const float* jcb,
             const MomentsDelta& din);
void add(const Moments& a, const Moments& b, const Moments& out);
void mul_const(const Moments& in, float c, const Moments& out);
void zero(const Moments& out);
void copy(const Moments& src, const Moments& dst, const CopyLayout& layout);
}  // namespace cpu

namespace cuda {
void act_fwd(Act act, const Moments& in, const Moments& out, float* jcb,
             Stream stream);
void act_bwd(const MomentsDelta& dout, const float* jcb,
             const MomentsDelta& din, Stream stream);
void add(const Moments& a, const Moments& b, const Moments& out, Stream stream);
void mul_const(const Moments& in, float c, const Moments& out, Stream stream);
void zero(const Moments& out, Stream stream);
void copy(const Moments& src, const Moments& dst, const CopyLayout& layout,
          Stream stream);
}  // namespace cuda

}  // namespace stealth::kern
