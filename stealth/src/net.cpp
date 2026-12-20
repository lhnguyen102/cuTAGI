#include "stealth/net.h"

#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "stealth/cuda_check.h"
#include "stealth/moments_view.h"

namespace stealth {

Net::Net(std::vector<std::shared_ptr<Layer>> layers, TraceFn trace)
    : layers_(std::move(layers)), trace_(std::move(trace)) {}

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
    plans_.clear();
    plan_ = nullptr;
    pool_.clear();
    provider_ = provider;
}

void Net::train() { train_ = true; }

void Net::eval() { train_ = false; }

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

void Net::require_train_plan(const char* caller) const {
    if (has_output_ && !plan_->key().train) {
        throw std::runtime_error(
            std::string(caller) +
            ": the last forward pass was in eval mode; call train first");
    }
}

Plan& Net::plan_for(const PlanKey& key) {
    for (const auto& plan : plans_) {
        if (plan->key() == key) {
            return *plan;
        }
    }
    Tape tape = trace_(key.inputs);
    if (tape.inputs.size() != 1 || tape.outputs.size() != 1 ||
        !(tape.shapes[tape.inputs[0]] == key.inputs[0])) {
        throw std::invalid_argument(
            "Net: the trace must have one input, of the given shape, and one "
            "output");
    }
    plans_.push_back(std::make_unique<Plan>(Plan::build(std::move(tape), key)));
    plan_builds_++;
    return *plans_.back();
}

Moments Net::forward(const float* mu_x, const float* var_x,
                     const Shape& shape) {
    has_output_ = has_delta_z_ = has_input_delta_ = false;
    require_params_here();
    plan_ = &plan_for({{shape}, train_});
    const std::vector<size_t>& slot_floats = plan_->slot_floats();
    if (pool_.size() < slot_floats.size()) {
        pool_.resize(slot_floats.size());
    }
    for (size_t i = 0; i < slot_floats.size(); i++) {
        pool_[i].reserve(provider_, slot_floats[i]);
    }
    const Tape& tape = plan_->tape();
    copy_from_host(provider_, plan_->edge(pool_, tape.inputs[0]), mu_x, var_x);
    Ctx ctx = this->ctx();
    plan_->forward(ctx, pool_);
    has_output_ = true;
    return plan_->edge(pool_, tape.outputs[0]);
}

void Net::observe(const ObservationModel& model) {
    if (!has_output_) {
        throw std::runtime_error("Net::observe: call forward first");
    }
    require_train_plan("Net::observe");
    has_delta_z_ = false;
    const NodeId output = plan_->tape().outputs[0];
    Ctx ctx = this->ctx();
    model.delta(ctx, plan_->edge(pool_, output), plan_->delta(pool_, output));
    has_delta_z_ = true;
}

void Net::set_delta_z(const float* dmu_z, const float* dvar_z,
                      const Shape& shape) {
    if (!has_output_) {
        throw std::runtime_error("Net::set_delta_z: call forward first");
    }
    require_train_plan("Net::set_delta_z");
    const NodeId output = plan_->tape().outputs[0];
    if (!(shape == plan_->tape().shapes[output])) {
        throw std::invalid_argument(
            "Net::set_delta_z: the delta and the output differ in shape");
    }
    const MomentsDelta delta = plan_->delta(pool_, output);
    copy_from_host(provider_, {delta.dmu, delta.dvar, nullptr, shape}, dmu_z,
                   dvar_z);
    has_delta_z_ = true;
}

void Net::backward() {
    require_train_plan("Net::backward");
    if (!has_delta_z_) {
        throw std::runtime_error(
            "Net::backward: call observe or set_delta_z first");
    }
    require_params_here();
    std::vector<MomentsDelta> input_deltas;
    if (input_state_update) {
        const Tape& tape = plan_->tape();
        input_delta_.reserve(provider_, tape.shapes[tape.inputs[0]]);
        input_deltas.push_back(input_delta_.as_delta());
    }
    Ctx ctx = this->ctx();
    plan_->backward(ctx, pool_, input_deltas);
    has_input_delta_ = input_state_update;
    has_param_delta_ = true;
}

MomentsDelta Net::input_delta() const {
    if (!has_input_delta_) {
        throw std::runtime_error(
            "Net::input_delta: set input_state_update, then call backward");
    }
    const Tape& tape = plan_->tape();
    if (tape.inputs[0] == tape.outputs[0]) {
        return plan_->delta(pool_, tape.outputs[0]);
    }
    return input_delta_.as_delta();
}

size_t Net::debug_buffer_bytes() const {
    size_t bytes = 0;
    for (const Buffer& slot : pool_) {
        bytes += slot.num_floats() * sizeof(float);
    }
    return bytes;
}

void Net::step() {
    if (!has_param_delta_) {
        throw std::runtime_error("Net::step: call backward first");
    }
    require_params_here();
    Ctx ctx = this->ctx();
    const float var_factor = var_decay_.next_factor();
    const Tape& tape = plan_->tape();
    const TapeNode* readout = nullptr;  // the last node with parameters
    for (const TapeNode& node : tape.nodes) {
        if (!node.layer->params().empty()) {
            readout = &node;
        }
    }
    for (const TapeNode& node : tape.nodes) {
        // The batch size of legacy Linear: all input dimensions but the last.
        const size_t batch_size = row_major(tape.shapes[node.in[0]]).rows;
        const float cap_factor = cap_factor_ > 0.0f
                                     ? cap_factor_
                                     : update::default_cap_factor(batch_size);
        const bool is_readout = &node == readout;
        for (Param* param : node.layer->params()) {
            const bool decays = !is_readout && update::has_var_decay(*param);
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
