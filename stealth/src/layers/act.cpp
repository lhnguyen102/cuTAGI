#include "stealth/layers/act.h"

namespace stealth {

std::string ElementwiseAct::repr() const {
    switch (act_) {
        case kern::Act::kReLU:
            return "ReLU";
        case kern::Act::kLeakyReLU:
            return "LeakyReLU";
        case kern::Act::kSigmoid:
            return "Sigmoid";
        case kern::Act::kTanh:
            return "Tanh";
        case kern::Act::kSoftplus:
            return "Softplus";
        case kern::Act::kMixtureReLU:
            return "MixtureReLU";
        case kern::Act::kMixtureSigmoid:
            return "MixtureSigmoid";
        case kern::Act::kMixtureTanh:
            return "MixtureTanh";
        case kern::Act::kEvenExp:
            return "EvenExp";
    }
    return "";
}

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

std::string RowwiseAct::repr() const {
    switch (act_) {
        case kern::RowAct::kSoftmax:
            return "Softmax";
        case kern::RowAct::kRemax:
            return "Remax";
        case kern::RowAct::kClosedFormSoftmax:
            return "ClosedFormSoftmax";
    }
    return "";
}

Shape RowwiseAct::out_shape(const std::vector<Shape>& in) const {
    return in.at(0);
}

void RowwiseAct::forward(Ctx& ctx, const std::vector<Moments>& in,
                         const Moments& out, Saved& saved) {
    saved.output = out;
    saved.jcb.reserve(ctx.provider, in[0].shape.size());
    kern::row_act_fwd(ctx.provider, act_, in[0], out, saved.jcb.data(),
                      ctx.stream);
}

void RowwiseAct::backward(Ctx& ctx, const MomentsDelta& dout,
                          const std::vector<MomentsDelta>& din,
                          const Saved& saved) {
    kern::row_act_bwd(ctx.provider, dout, saved.output.mu, saved.jcb.data(),
                      din[0], ctx.stream);
}

}  // namespace stealth
