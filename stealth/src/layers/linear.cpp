#include "stealth/layers/linear.h"

#include <stdexcept>
#include <utility>

#include "stealth/moments_view.h"
#include "stealth/param_init.h"
#include "stealth/tune/moment_gemm.h"
#include "stealth/tune/registry.h"

namespace stealth {
namespace {

Param make_param(std::string name, const Shape& shape, float scale,
                 float gain) {
    return {std::move(name), gaussian_init(shape, scale, gain),
            MomentsBuffer(kern::Provider::kCpu, shape)};
}

// What pick() tunes for CUDA; kern::cpu takes no Cfg.
template <class Pick>
kern::Cfg cfg_for(const Ctx& ctx, const Pick& pick) {
    return ctx.provider == kern::Provider::kCuda ? pick() : kern::Cfg{};
}

}  // namespace

Linear::Linear(int in_size, int out_size, bool has_bias, float gain_weight,
               float gain_bias, const std::string& init_method)
    : in_size_(in_size), out_size_(out_size) {
    const float scale = init_scale(init_method, in_size, out_size);
    weight_ =
        make_param("weight", {2, {out_size, in_size}}, scale, gain_weight);
    if (has_bias) {
        bias_ = make_param("bias", {1, {out_size}}, scale, gain_bias);
    }
}

std::string Linear::repr() const {
    return "Linear(" + std::to_string(in_size_) + ", " +
           std::to_string(out_size_) + ")";
}

std::string Linear::kernel(const Saved& saved) const {
    return saved.fwd_cfg ? "moment_gemm_fwd " + tune::cfg_name(*saved.fwd_cfg)
                         : "moment_gemm_fwd";
}

Shape Linear::out_shape(const std::vector<Shape>& in) const {
    Shape shape = in.at(0);
    int& last = shape.dims[shape.rank - 1];
    if (last != in_size_) {
        throw std::invalid_argument(
            "Linear: the last dimension of the input is " +
            std::to_string(last) + ", not " + std::to_string(in_size_));
    }
    last = out_size_;
    return shape;
}

void Linear::forward(Ctx& ctx, const std::vector<Moments>& in,
                     const Moments& out, Saved& saved) {
    const MomentsView x = row_major(in[0]);
    const MomentsView weight = k_major_weight(weight_.value.as_moments());
    const MomentsView z = row_major(out);
    kern::GemmEpi epi;
    if (bias_) {
        const Moments bias = bias_->value.as_moments();
        epi = {bias.mu, bias.var};
    }
    const kern::Cfg cfg = cfg_for(ctx, [&] {
        return tune::pick_moment_gemm_fwd(ctx.tuner, x, weight, z.layout, epi,
                                          ctx.stream);
    });
    kern::moment_gemm_fwd(ctx.provider, x, weight, z, epi, cfg, ctx.workspace,
                          ctx.stream);
    saved.input = in[0];
    if (ctx.provider == kern::Provider::kCuda) {
        saved.fwd_cfg = cfg;
    }
}

void Linear::backward(Ctx& ctx, const MomentsDelta& dout,
                      const std::vector<MomentsDelta>& din, const Saved&) {
    const MomentsDeltaView dz = row_major(dout);
    const MomentsView weight = k_major_weight(weight_.value.as_moments());
    const MomentsDeltaView dx = row_major(din[0]);
    const kern::Cfg cfg = cfg_for(ctx, [&] {
        return tune::pick_moment_gemm_bwd_in(ctx.tuner, dz, weight, dx.layout,
                                             ctx.stream);
    });
    kern::moment_gemm_bwd_in(ctx.provider, dz, weight, dx, cfg, ctx.workspace,
                             ctx.stream);
}

void Linear::param_delta(Ctx& ctx, const MomentsDelta& dout,
                         const Saved& saved) {
    const MomentsView x = row_major(saved.input);
    const MomentsDeltaView dz = row_major(dout);
    const MomentsView weight = k_major_weight(weight_.value.as_moments());
    const MomentsDeltaView dweight = k_major_weight(weight_.delta.as_delta());
    const kern::Cfg cfg = cfg_for(ctx, [&] {
        return tune::pick_moment_gemm_bwd_par(ctx.tuner, x, dz, weight,
                                              dweight.layout, ctx.stream);
    });
    kern::moment_gemm_bwd_par(ctx.provider, x, dz, weight, dweight, cfg,
                              ctx.workspace, ctx.stream);
    if (bias_) {
        kern::moment_gemm_bwd_bias(ctx.provider, dz,
                                   bias_->value.as_moments().var,
                                   bias_->delta.as_delta(), ctx.stream);
    }
}

std::vector<Param*> Linear::params() {
    if (bias_) {
        return {&weight_, &*bias_};
    }
    return {&weight_};
}

}  // namespace stealth
