#include "stealth/kern/elementwise.h"

#include <algorithm>

#include "../act_math.h"
#include "../copy_offsets.h"

namespace stealth::kern::cpu {

void act_fwd(Act act, const Moments& in, const Moments& out, float* jcb) {
    for (size_t i = 0; i < in.shape.size(); i++) {
        const ActAt at = act_at(act, in.mu[i], in.var[i], i);
        out.mu[i] = at.mu;
        out.var[i] = at.var;
        jcb[i] = at.jcb;
    }
}

void act_bwd(const MomentsDelta& dout, const float* jcb,
             const MomentsDelta& din) {
    for (size_t i = 0; i < dout.shape.size(); i++) {
        din.dmu[i] = jcb[i] * dout.dmu[i];
        din.dvar[i] = jcb[i] * dout.dvar[i] * jcb[i];
    }
}

void add(const Moments& a, const Moments& b, const Moments& out) {
    for (size_t i = 0; i < out.shape.size(); i++) {
        out.mu[i] = a.mu[i] + b.mu[i];
        out.var[i] = a.var[i] + b.var[i];
    }
}

void mul_const(const Moments& in, float c, const Moments& out) {
    for (size_t i = 0; i < out.shape.size(); i++) {
        out.mu[i] = c * in.mu[i];
        out.var[i] = c * c * in.var[i];
    }
}

void zero(const Moments& out) {
    std::fill_n(out.mu, out.shape.size(), 0.0f);
    std::fill_n(out.var, out.shape.size(), 0.0f);
}

void copy(const Moments& src, const Moments& dst, const CopyLayout& layout) {
    for (size_t i = 0; i < layout.size(); i++) {
        const CopyOffsets at = copy_offsets(layout, i);
        dst.mu[at.dst] = src.mu[at.src];
        dst.var[at.dst] = src.var[at.src];
    }
}

}  // namespace stealth::kern::cpu
