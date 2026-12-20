#include "stealth/net.h"

#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "stealth/cuda_check.h"
#include "stealth/moments_view.h"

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
    has_output_ = has_delta_z_ = has_input_delta_ = has_param_delta_ = false;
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

void Net::observe(const ObservationModel& model) {
    if (!has_output_) {
        throw std::runtime_error("Net::observe: call forward first");
    }
    has_delta_z_ = false;
    deltas_.back().reserve(provider_, moments_.back().shape());
    Ctx ctx = this->ctx();
    model.delta(ctx, moments_.back().as_moments(), deltas_.back().as_delta());
    has_delta_z_ = true;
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
        throw std::runtime_error(
            "Net::backward: call observe or set_delta_z first");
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
    has_param_delta_ = true;
}

const MomentsBuffer& Net::input_delta() const {
    if (!has_input_delta_) {
        throw std::runtime_error(
            "Net::input_delta: set input_state_update, then call backward");
    }
    return deltas_.front();
}

size_t Net::readout_index() const {
    for (size_t i = layers_.size(); i-- > 0;) {
        if (!layers_[i]->params().empty()) {
            return i;
        }
    }
    return layers_.size();
}

void Net::step() {
    if (!has_param_delta_) {
        throw std::runtime_error("Net::step: call backward first");
    }
    require_params_here();
    Ctx ctx = this->ctx();
    const float var_factor = var_decay_.next_factor();
    const size_t readout = readout_index();
    for (size_t i = 0; i < layers_.size(); i++) {
        // The batch size of legacy Linear: all input dimensions but the last.
        const size_t batch_size = row_major(moments_[i].shape()).rows;
        const float cap_factor = cap_factor_ > 0.0f
                                     ? cap_factor_
                                     : update::default_cap_factor(batch_size);
        for (Param* param : layers_[i]->params()) {
            const bool decays = i != readout && update::has_var_decay(*param);
            update::step(ctx, *param, cap_factor, decays ? var_factor : 1.0f);
        }
    }
    has_param_delta_ = false;
}

void Net::set_cap_factor(float cap_factor) { cap_factor_ = cap_factor; }

void Net::set_var_decay(float tau, float min_gain) {
    var_decay_.tau = tau;
    var_decay_.min_gain = min_gain;
}

std::vector<std::pair<std::string, Param*>> Net::named_params() const {
    std::vector<std::pair<std::string, Param*>> named;
    for (size_t i = 0; i < layers_.size(); i++) {
        for (Param* param : layers_[i]->params()) {
            named.emplace_back(std::to_string(i) + "." + param->name, param);
        }
    }
    return named;
}

StateDict Net::state_dict() const {
    StateDict state_dict;
    for (const auto& [name, param] : named_params()) {
        const Shape& shape = param->value.shape();
        HostTensor mu{shape, std::vector<float>(shape.size())};
        HostTensor var = mu;
        param->value.copy_to_host(mu.values.data(), var.values.data());
        state_dict.emplace_back(name + ".mu", std::move(mu));
        state_dict.emplace_back(name + ".var", std::move(var));
    }
    return state_dict;
}

void Net::load_state_dict(const StateDict& state_dict) {
    std::map<std::string, const HostTensor*> unused;
    for (const auto& [key, tensor] : state_dict) {
        unused[key] = &tensor;
    }
    // Checks every tensor before the first copy.
    struct Load {
        Param* param;
        const float* mu;
        const float* var;
    };
    std::vector<Load> loads;
    std::string missing;
    const auto take = [&](const std::string& key, const Param& param) {
        const auto it = unused.find(key);
        if (it == unused.end()) {
            missing += " " + key;
            return static_cast<const float*>(nullptr);
        }
        if (!(it->second->shape == param.value.shape())) {
            throw std::invalid_argument("Net::load_state_dict: " + key +
                                        " differs in shape from the parameter");
        }
        const float* values = it->second->values.data();
        unused.erase(it);
        return values;
    };
    for (const auto& [name, param] : named_params()) {
        const float* mu = take(name + ".mu", *param);
        const float* var = take(name + ".var", *param);
        loads.push_back({param, mu, var});
    }
    if (!missing.empty()) {
        throw std::invalid_argument("Net::load_state_dict: missing" + missing);
    }
    if (!unused.empty()) {
        std::string unexpected;
        for (const auto& entry : unused) {
            unexpected += " " + entry.first;
        }
        throw std::invalid_argument("Net::load_state_dict: unexpected" +
                                    unexpected);
    }
    for (const Load& load : loads) {
        load.param->value.copy_from_host(load.mu, load.var);
    }
    has_param_delta_ = false;
}

}  // namespace stealth
