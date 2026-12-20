#include "stealth/layers/act.h"

namespace stealth {

Shape ElementwiseAct::out_shape(const std::vector<Shape>& in) const {
    return in.at(0);
}

void ElementwiseAct::forward(Ctx& ctx, const std::vector<Moments>& in,
                             const Moments& out, Saved& saved) {
    saved.jcb.reserve(ctx.provider, in[0].shape.size());
    kern::act_fwd(ctx.provider, act_, in[0], out, saved.jcb.data(), ctx.stream);
}

void ElementwiseAct::backward(Ctx& ctx, const MomentsDelta& dout,
                              const std::vector<MomentsDelta>& din,
                              const Saved& saved) {
    kern::act_bwd(ctx.provider, dout, saved.jcb.data(), din[0], ctx.stream);
}

}  // namespace stealth
