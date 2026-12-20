#include "stealth/net.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "stealth/cuda_check.h"

namespace stealth {

Net::Net(std::vector<std::shared_ptr<Layer>> layers)
    : layers_(std::move(layers)),
      moments_(layers_.size() + 1),
      deltas_(layers_.size() + 1),
      saved_(layers_.size()) {}

void Net::DestroyStream::operator()(Stream stream) const {
    cudaStreamDestroy(stream);
}

Ctx Net::ctx() {
    return {provider_, stream_.get(), workspace_, tune::process_tuner()};
}

void Net::to(kern::Provider provider) {
    has_output_ = has_delta_z_ = has_input_delta_ = false;
    if (provider == kern::Provider::kCuda && stream_ == nullptr) {
        Stream stream = nullptr;
        check_cuda(cudaStreamCreate(&stream), "Net::to");
        stream_.reset(stream);
    }
    for (const auto& layer : layers_) {
        for (Param* param : layer->params()) {
            param->value = param->value.copy_to(provider);
            param->delta = MomentsBuffer(provider, param->value.shape());
        }
    }
    provider_ = provider;
}

void Net::require_params_here() const {
    for (const auto& layer : layers_) {
        for (const Param* param : layer->params()) {
            if (param->value.provider() != provider_) {
                throw std::runtime_error(
                    "Net: " + param->name +
                    " is on another device than the net; call to_device");
            }
        }
    }
}

const MomentsBuffer& Net::forward(const float* mu_x, const float* var_x,
                                  const Shape& shape) {
    has_output_ = has_delta_z_ = has_input_delta_ = false;
    require_params_here();
    Ctx ctx = this->ctx();
    moments_.front().reserve(provider_, shape);
    moments_.front().copy_from_host(mu_x, var_x);
    for (size_t i = 0; i < layers_.size(); i++) {
        MomentsBuffer& out = moments_[i + 1];
        out.reserve(provider_, layers_[i]->out_shape({moments_[i].shape()}));
        layers_[i]->forward(ctx, {moments_[i].as_moments()}, out.as_moments(),
                            saved_[i]);
    }
    has_output_ = true;
    return moments_.back();
}

void Net::set_delta_z(const float* dmu_z, const float* dvar_z,
                      const Shape& shape) {
    if (!has_output_) {
        throw std::runtime_error("Net::set_delta_z: call forward first");
    }
    if (!(shape == moments_.back().shape())) {
        throw std::invalid_argument(
            "Net::set_delta_z: the delta and the output differ in shape");
    }
    deltas_.back().reserve(provider_, shape);
    deltas_.back().copy_from_host(dmu_z, dvar_z);
    has_delta_z_ = true;
}

void Net::backward() {
    if (!has_delta_z_) {
        throw std::runtime_error("Net::backward: call set_delta_z first");
    }
    require_params_here();
    Ctx ctx = this->ctx();
    for (size_t i = layers_.size(); i-- > 0;) {
        const MomentsDelta dout = deltas_[i + 1].as_delta();
        if (i > 0 || input_state_update) {
            deltas_[i].reserve(provider_, moments_[i].shape());
            layers_[i]->backward(ctx, dout, {deltas_[i].as_delta()}, saved_[i]);
        }
        layers_[i]->param_delta(ctx, dout, saved_[i]);
    }
    has_input_delta_ = input_state_update;
}

const MomentsBuffer& Net::input_delta() const {
    if (!has_input_delta_) {
        throw std::runtime_error(
            "Net::input_delta: set input_state_update, then call backward");
    }
    return deltas_.front();
}

}  // namespace stealth
