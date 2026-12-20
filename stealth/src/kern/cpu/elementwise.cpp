#include "stealth/kern/elementwise.h"

#include "../act_math.h"

namespace stealth::kern::cpu {

void act_fwd(Act act, const Moments& in, const Moments& out, float* jcb) {
    for (size_t i = 0; i < in.shape.size(); i++) {
        const ActAt at = act_at(act, in.mu[i]);
        out.mu[i] = at.mu;
        out.var[i] = at.jcb * in.var[i] * at.jcb;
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

}  // namespace stealth::kern::cpu
