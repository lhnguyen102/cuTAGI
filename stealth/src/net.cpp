#include "stealth/net.h"

#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "stealth/cuda_check.h"
#include "stealth/kern/provider.h"
#include "stealth/moments_view.h"

namespace stealth {
namespace {

// The nodes with parameters whose output reaches no other node with
// parameters.
std::vector<bool> readout_nodes(const Tape& tape) {
    std::vector<bool> reaches_params(tape.shapes.size(), false);
    std::vector<bool> readouts(tape.nodes.size(), false);
    for (size_t i = tape.nodes.size(); i-- > 0;) {
        const TapeNode& node = tape.nodes[i];
        const bool has_params = !node.layer->params().empty();
        readouts[i] = has_params && !reaches_params[node.out];
        for (NodeId id : node.in) {
            reaches_params[id] =
                reaches_params[id] || has_params || reaches_params[node.out];
        }
    }
    return readouts;
}

}  // namespace

Net::Net(NamedLayers layers, TraceFn trace)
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
    for (const auto& [path, layer] : layers_) {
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
    for (const auto& [path, layer] : layers_) {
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

void Net::require_output(const char* caller) const {
    if (!has_output_) {
        throw std::runtime_error(std::string(caller) + ": call forward first");
    }
}

void Net::require_one_output(const char* caller) const {
    require_output(caller);
    if (plan_->tape().outputs.size() != 1) {
        throw std::invalid_argument(
            std::string(caller) +
            ": the net has several outputs; observe each of them");
    }
}

Plan& Net::plan_for(const PlanKey& key) {
    for (const auto& plan : plans_) {
        if (plan->key() == key) {
            return *plan;
        }
    }
    Tape tape = trace_(key.inputs);
    bool inputs_match = tape.inputs.size() == key.inputs.size();
    for (size_t j = 0; inputs_match && j < key.inputs.size(); j++) {
        inputs_match = tape.shapes[tape.inputs[j]] == key.inputs[j];
    }
    if (!inputs_match || tape.outputs.empty()) {
        throw std::invalid_argument(
            "Net: the trace must have the given inputs, of the given shapes, "
            "and an output");
    }
    plans_.push_back(std::make_unique<Plan>(Plan::build(std::move(tape), key)));
    plan_builds_++;
    return *plans_.back();
}

std::vector<Moments> Net::forward(const std::vector<HostMoments>& inputs) {
    has_output_ = has_delta_z_ = has_input_delta_ = false;
    require_params_here();
    PlanKey key{{}, train_, keep_edges};
    for (const HostMoments& input : inputs) {
        key.inputs.push_back(input.shape);
    }
    plan_ = &plan_for(key);
    const std::vector<size_t>& slot_floats = plan_->slot_floats();
    if (pool_.size() < slot_floats.size()) {
        pool_.resize(slot_floats.size());
    }
    for (size_t i = 0; i < slot_floats.size(); i++) {
        pool_[i].reserve(provider_, slot_floats[i]);
    }
    const Tape& tape = plan_->tape();
    for (size_t j = 0; j < inputs.size(); j++) {
        copy_from_host(provider_, plan_->edge(pool_, tape.inputs[j]),
                       inputs[j].mu, inputs[j].var);
    }
    Ctx ctx = this->ctx();
    plan_->forward(ctx, pool_);
    has_output_ = true;
    std::vector<Moments> outputs;
    for (NodeId id : tape.outputs) {
        outputs.push_back(plan_->edge(pool_, id));
    }
    return outputs;
}

void Net::observe(const ObservationModel& model) {
    require_one_output("Net::observe");
    observe(std::vector<Observation>{{0, &model}});
}

void Net::observe(const std::vector<Observation>& observations) {
    require_output("Net::observe");
    require_train_plan("Net::observe");
    const std::vector<NodeId>& outputs = plan_->tape().outputs;
    std::vector<const ObservationModel*> model_of(outputs.size(), nullptr);
    for (const Observation& observation : observations) {
        if (observation.output >= outputs.size() ||
            model_of[observation.output] != nullptr) {
            throw std::invalid_argument("Net::observe: output " +
                                        std::to_string(observation.output) +
                                        " does not exist or is observed twice");
        }
        model_of[observation.output] = observation.model;
    }
    has_delta_z_ = false;
    Ctx ctx = this->ctx();
    for (size_t i = 0; i < outputs.size(); i++) {
        const MomentsDelta delta = plan_->output_delta(pool_, i);
        if (model_of[i] == nullptr) {
            kern::zero(provider_, as_moments(delta), ctx.stream);
        } else {
            model_of[i]->delta(ctx, plan_->edge(pool_, outputs[i]), delta);
        }
    }
    has_delta_z_ = true;
}

void Net::set_delta_z(const float* dmu_z, const float* dvar_z,
                      const Shape& shape) {
    require_one_output("Net::set_delta_z");
    require_train_plan("Net::set_delta_z");
    const MomentsDelta delta = plan_->output_delta(pool_, 0);
    if (!(shape == delta.shape)) {
        throw std::invalid_argument(
            "Net::set_delta_z: the delta and the output differ in shape");
    }
    copy_from_host(provider_, as_moments(delta), dmu_z, dvar_z);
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
        input_deltas_.resize(tape.inputs.size());
        for (size_t j = 0; j < tape.inputs.size(); j++) {
            input_deltas_[j].reserve(provider_, tape.shapes[tape.inputs[j]]);
            input_deltas.push_back(input_deltas_[j].as_delta());
        }
    }
    Ctx ctx = this->ctx();
    plan_->backward(ctx, pool_, input_deltas);
    has_input_delta_ = input_state_update;
    has_param_delta_ = true;
}

std::vector<MomentsDelta> Net::input_delta() const {
    if (!has_input_delta_) {
        throw std::runtime_error(
            "Net::input_delta: set input_state_update, then call backward");
    }
    std::vector<MomentsDelta> deltas;
    for (size_t j = 0; j < plan_->tape().inputs.size(); j++) {
        deltas.push_back(input_deltas_[j].as_delta());
    }
    return deltas;
}

Graph Net::graph() const {
    require_output("Net::graph");
    const Tape& tape = plan_->tape();
    std::map<const Layer*, std::string> path_of;
    for (const auto& [path, layer] : layers_) {
        path_of.emplace(layer.get(), path);
    }
    std::map<const Layer*, int> num_nodes_of;
    for (const TapeNode& node : tape.nodes) {
        num_nodes_of[node.layer.get()]++;
    }

    Graph graph;
    graph.outputs = tape.outputs;
    for (NodeId id : tape.inputs) {
        graph.nodes.push_back({id,
                               "input#" + std::to_string(id),
                               "Input",
                               {},
                               tape.shapes[id],
                               "",
                               0});
    }
    for (size_t i = 0; i < tape.nodes.size(); i++) {
        const TapeNode& node = tape.nodes[i];
        const Layer* layer = node.layer.get();
        const std::string repr = layer->repr();
        const auto path = path_of.find(layer);
        const bool has_path = path != path_of.end();
        std::string name =
            has_path ? path->second : repr.substr(0, repr.find('('));
        if (!has_path || num_nodes_of[layer] > 1) {
            name += "#" + std::to_string(node.out);
        }
        size_t num_params = 0;
        for (const Param* param : node.layer->params()) {
            num_params += param->value.shape().size();
        }
        graph.nodes.push_back({node.out, std::move(name), repr, node.in,
                               tape.shapes[node.out],
                               plan_->kernel(static_cast<int>(i)), num_params});
    }
    return graph;
}

Moments Net::inspect(const std::string& name) const {
    require_output("Net::inspect");
    if (!plan_->key().keep_edges) {
        throw std::runtime_error(
            "Net::inspect: set keep_edges, then call forward");
    }
    for (const GraphNode& node : graph().nodes) {
        if (node.name == name) {
            return plan_->edge(pool_, node.id);
        }
    }
    throw std::invalid_argument("Net::inspect: no node " + name +
                                "; graph lists the names");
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
    const std::vector<bool> readouts = readout_nodes(tape);
    for (size_t i = 0; i < tape.nodes.size(); i++) {
        const TapeNode& node = tape.nodes[i];
        // The batch size of legacy Linear: all input dimensions but the last.
        const size_t batch_size = row_major(tape.shapes[node.in[0]]).rows;
        const float cap_factor = cap_factor_ > 0.0f
                                     ? cap_factor_
                                     : update::default_cap_factor(batch_size);
        const bool is_readout = readouts[i];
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
    for (const auto& [path, layer] : layers_) {
        for (Param* param : layer->params()) {
            named.emplace_back(path + "." + param->name, param);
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
