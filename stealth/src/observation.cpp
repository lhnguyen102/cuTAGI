#include "stealth/observation.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "stealth/kern/provider.h"

namespace stealth {
namespace {

void require_shape(const HostTensor& x, const Shape& shape, const char* name) {
    if (!(x.shape == shape)) {
        throw std::invalid_argument(std::string("observe: ") + name +
                                    " does not have the shape of the output");
    }
}

Buffer copy_to_provider(const Ctx& ctx, const HostTensor& x) {
    Buffer buffer(ctx.provider, x.values.size());
    copy_from_host(ctx.provider, buffer.data(), x.values.data(),
                   x.values.size());
    return buffer;
}

}  // namespace

Gaussian::Gaussian(HostTensor y, HostTensor var_obs)
    : y_(std::move(y)), var_obs_(std::move(var_obs)) {}

void Gaussian::delta(Ctx& ctx, const Moments& out,
                     const MomentsDelta& dout) const {
    require_shape(y_, out.shape, "y");
    require_shape(var_obs_, out.shape, "var_obs");
    const Buffer y = copy_to_provider(ctx, y_);
    const Buffer var_obs = copy_to_provider(ctx, var_obs_);
    kern::observe_gaussian(ctx.provider, out, y.data(), var_obs.data(), dout,
                           ctx.stream);
}

Heteroscedastic::Heteroscedastic(HostTensor y) : y_(std::move(y)) {}

void Heteroscedastic::delta(Ctx& ctx, const Moments& out,
                            const MomentsDelta& dout) const {
    Shape pairs = out.shape;
    int& last = pairs.dims[pairs.rank - 1];
    if (last % 2 != 0) {
        throw std::invalid_argument(
            "observe: heteroscedastic needs an even last dimension of the "
            "output, (mean, noise variance) pairs");
    }
    last /= 2;
    if (!(y_.shape == pairs)) {
        throw std::invalid_argument(
            "observe: y does not have the shape of the output with its last "
            "dimension halved");
    }
    const Buffer y = copy_to_provider(ctx, y_);
    kern::observe_heteroscedastic(ctx.provider, out, y.data(), dout,
                                  ctx.stream);
}

FromGrad::FromGrad(HostTensor grad, HostTensor fisher)
    : grad_(std::move(grad)), fisher_(std::move(fisher)) {
    for (const float f : fisher_.values) {
        if (f < 0.0f) {
            throw std::invalid_argument("FromGrad: fisher is negative");
        }
    }
}

void FromGrad::delta(Ctx& ctx, const Moments& out,
                     const MomentsDelta& dout) const {
    require_shape(grad_, out.shape, "grad");
    require_shape(fisher_, out.shape, "fisher");
    const Buffer grad = copy_to_provider(ctx, grad_);
    const Buffer fisher = copy_to_provider(ctx, fisher_);
    kern::observe_from_grad(ctx.provider, out, grad.data(), fisher.data(), dout,
                            ctx.stream);
}

}  // namespace stealth
