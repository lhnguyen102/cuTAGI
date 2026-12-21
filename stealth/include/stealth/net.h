#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "stealth/buffer.h"
#include "stealth/layer.h"
#include "stealth/observation.h"
#include "stealth/plan.h"
#include "stealth/stream.h"
#include "stealth/update.h"
#include "stealth/workspace.h"

namespace stealth {

// Parameter tensors in layer order, named by the path of their layer plus
// ".mu" or ".var": "0.weight.mu", "block.linear.bias.var".
using StateDict = std::vector<std::pair<std::string, HostTensor>>;

// Layers by path, as torch.nn.Module.named_modules names them.
using NamedLayers = std::vector<std::pair<std::string, std::shared_ptr<Layer>>>;

// Records the layer calls of a forward pass on inputs of the given shapes.
using TraceFn = std::function<Tape(const std::vector<Shape>& inputs)>;

// A net input in host memory. A null var means zero variance.
struct HostMoments {
    const float* mu;
    const float* var;
    Shape shape;
};

// An observation of the output with this index.
struct Observation {
    size_t output;
    const ObservationModel* model;
};

// An edge of a plan with the node that writes it.
struct GraphNode {
    NodeId id;
    // Unique: the path of the layer. "<path>#<id>" if the layer runs at
    // several nodes, "<kind>#<id>" if it has no path: a primitive, an input.
    std::string name;
    std::string layer;  // Layer::repr, or "Input" for a net input
    std::vector<NodeId> reads;
    Shape shape;
    std::string kernel;  // Plan::kernel; empty for a net input
    size_t num_params;
};

struct Graph {
    std::vector<GraphNode> nodes;  // by id
    std::vector<NodeId> outputs;
};

// Layers that run as `trace` records them. A forward pass traces and builds a
// Plan once per PlanKey and reuses it after. The tensors passed in are in host
// memory, the returned ones where the net runs.
class Net {
   public:
    // `layers` hold the parameters, in state_dict order.
    Net(NamedLayers layers, TraceFn trace);

    // Moves the parameters. Their deltas restart at zero, and the next call
    // must be forward. A new net runs on the CPU.
    void to(kern::Provider provider);
    kern::Provider provider() const { return provider_; }

    // Forward passes from now on are for training (the default), or for
    // evaluation: no observe or backward after them.
    void train();
    void eval();

    // One per net input. Returns the outputs.
    std::vector<Moments> forward(const std::vector<HostMoments>& inputs);

    // Sets the delta of the output of a net with one output from an
    // observation of it.
    void observe(const ObservationModel& model);

    // Sets the delta of each observed output; the others get delta 0.
    void observe(const std::vector<Observation>& observations);

    // The delta of the output of a net with one output, in its shape.
    void set_delta_z(const float* dmu_z, const float* dvar_z,
                     const Shape& shape);

    // Computes the delta of every parameter, and input_delta() if
    // input_state_update is set.
    void backward();

    // One per net input.
    std::vector<MomentsDelta> input_delta() const;

    // Adds the deltas of the last backward pass to the parameters.
    void step();

    // Clips each delta of step to sqrt(var) / cap_factor. 0 restores the
    // default, update::default_cap_factor of each layer's batch size.
    void set_cap_factor(float cap_factor);

    // update::VarDecay on the weights of every layer but the readouts: the
    // layers with parameters that no other layer with parameters reads from.
    // Keeps the number of steps decayed so far.
    void set_var_decay(float tau, float min_gain);

    StateDict state_dict() const;

    // Throws std::invalid_argument, and changes no parameter, if a name is
    // missing or unexpected or a shape differs from the parameter's. The next
    // step needs a new backward.
    void load_state_dict(const StateDict& state_dict);

    // The plan of the last forward pass.
    Graph graph() const;

    // The moments that the last forward pass gave the node of this
    // GraphNode::name. Needs keep_edges set before that pass.
    Moments inspect(const std::string& name) const;

    bool input_state_update = false;
    // Forward passes from now on keep every edge until the next one. Off,
    // edges and deltas share buffers.
    bool keep_edges = false;

    int debug_plan_builds() const { return plan_builds_; }
    // Bytes of the pool that holds edges and deltas.
    size_t debug_buffer_bytes() const;

   private:
    struct DestroyStream {
        void operator()(Stream stream) const;
    };

    // Throws if another net that shares a layer has moved its parameters.
    void require_params_here() const;
    // Throws if the last forward pass was for evaluation.
    void require_train_plan(const char* caller) const;
    // Throws unless there was a forward pass.
    void require_output(const char* caller) const;
    // Throws unless there was a forward pass and it had one output.
    void require_one_output(const char* caller) const;
    Ctx ctx();
    Plan& plan_for(const PlanKey& key);
    // "<layer path>.<param name>" -> parameter.
    std::vector<std::pair<std::string, Param*>> named_params() const;

    NamedLayers layers_;
    TraceFn trace_;
    kern::Provider provider_ = kern::Provider::kCpu;
    std::unique_ptr<CUstream_st, DestroyStream> stream_;
    Workspace workspace_;
    bool train_ = true;
    std::vector<std::unique_ptr<Plan>> plans_;
    Plan* plan_ = nullptr;  // of the last forward pass
    BufferPool pool_;
    std::vector<MomentsBuffer> input_deltas_;
    int plan_builds_ = 0;
    // What the next calls may use: a forward pass, a delta of its output,
    // parameter deltas not yet stepped.
    bool has_output_ = false;
    bool has_delta_z_ = false;
    bool has_input_delta_ = false;
    bool has_param_delta_ = false;
    float cap_factor_ = 0.0f;
    update::VarDecay var_decay_;
};

}  // namespace stealth
