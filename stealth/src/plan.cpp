#include "stealth/plan.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "stealth/kern/provider.h"

namespace stealth {
namespace {

constexpr int kNone = -1;

// The steps at which a buffer is written first and read last. A plan of n
// nodes writes its inputs at step 0, runs forward node i at step i + 1, gets
// its output deltas at step n + 1 and runs backward node i at step 2n + 1 - i.
struct Lifetime {
    int first_write;
    int last_read;
    size_t floats;
    int* slot;
};

// Gives each lifetime a slot that no overlapping lifetime holds: the smallest
// free slot that fits, else the largest free slot, grown. Returns the floats
// of each slot.
std::vector<size_t> assign_slots(std::vector<Lifetime> lifetimes) {
    std::stable_sort(lifetimes.begin(), lifetimes.end(),
                     [](const Lifetime& a, const Lifetime& b) {
                         return a.first_write < b.first_write;
                     });
    std::vector<size_t> slot_floats;
    std::vector<int> busy_until;
    for (const Lifetime& lifetime : lifetimes) {
        const auto better = [&](int slot, int than) {
            const bool fits = slot_floats[slot] >= lifetime.floats;
            if (fits != (slot_floats[than] >= lifetime.floats)) {
                return fits;
            }
            return fits ? slot_floats[slot] < slot_floats[than]
                        : slot_floats[slot] > slot_floats[than];
        };
        int pick = kNone;
        for (int slot = 0; slot < static_cast<int>(slot_floats.size());
             slot++) {
            if (busy_until[slot] < lifetime.first_write &&
                (pick == kNone || better(slot, pick))) {
                pick = slot;
            }
        }
        if (pick == kNone) {
            pick = static_cast<int>(slot_floats.size());
            slot_floats.push_back(0);
            busy_until.push_back(0);
        }
        slot_floats[pick] = std::max(slot_floats[pick], lifetime.floats);
        busy_until[pick] = lifetime.last_read;
        *lifetime.slot = pick;
    }
    return slot_floats;
}

}  // namespace

bool operator==(const PlanKey& a, const PlanKey& b) {
    return a.inputs == b.inputs && a.train == b.train &&
           a.keep_edges == b.keep_edges;
}

Plan Plan::build(Tape tape, const PlanKey& key) {
    const int num_nodes = static_cast<int>(tape.nodes.size());
    const int num_edges = static_cast<int>(tape.shapes.size());
    const int num_outputs = static_cast<int>(tape.outputs.size());
    const int output_step = num_nodes + 1;
    const int end = 2 * num_nodes + 2;
    const auto forward_step = [](int node) { return node + 1; };
    const auto backward_step = [&](int node) {
        return 2 * num_nodes + 1 - node;
    };
    const auto layer = [&](int node) -> Layer& {
        return *tape.nodes[node].layer;
    };

    struct Read {
        int node;
        int input;
    };
    std::vector<int> writer(num_edges, kNone);
    std::vector<std::vector<Read>> readers(num_edges);
    std::vector<std::vector<int>> outputs_of(num_edges);
    std::map<const Layer*, int> node_of_params;
    for (int node = 0; node < num_nodes; node++) {
        const TapeNode& tape_node = tape.nodes[node];
        writer[tape_node.out] = node;
        for (int k = 0; k < static_cast<int>(tape_node.in.size()); k++) {
            readers[tape_node.in[k]].push_back({node, k});
        }
        if (!layer(node).params().empty() &&
            !node_of_params.emplace(&layer(node), node).second) {
            throw std::invalid_argument(
                "Plan: the layer of node #" + std::to_string(node) +
                " also runs at node #" +
                std::to_string(node_of_params[&layer(node)]) +
                "; a layer with parameters runs once per forward pass");
        }
    }
    for (int i = 0; i < num_outputs; i++) {
        outputs_of[tape.outputs[i]].push_back(i);
    }

    Plan plan;
    plan.input_index_.assign(num_edges, kNone);
    for (size_t j = 0; j < tape.inputs.size(); j++) {
        plan.input_index_[tape.inputs[j]] = static_cast<int>(j);
    }
    plan.live_.assign(num_nodes, false);
    for (int node = num_nodes; node-- > 0;) {
        const NodeId out = tape.nodes[node].out;
        bool live = !outputs_of[out].empty();
        for (const Read& read : readers[out]) {
            live = live || plan.live_[read.node];
        }
        plan.live_[node] = live;
    }
    plan.root_.resize(num_edges);
    plan.offset_.assign(num_edges, 0);
    for (NodeId id = 0; id < num_edges; id++) {
        plan.root_[id] = id;
    }
    for (const TapeNode& node : tape.nodes) {
        std::vector<Shape> in_shapes;
        for (NodeId id : node.in) {
            in_shapes.push_back(tape.shapes[id]);
        }
        if (const auto offset = node.layer->view_offset(in_shapes)) {
            plan.root_[node.out] = plan.root_[node.in[0]];
            plan.offset_[node.out] = plan.offset_[node.in[0]] + *offset;
        }
    }

    plan.edge_slot_.assign(num_edges, kNone);
    plan.delta_slot_.assign(num_edges, kNone);
    plan.output_slot_.assign(num_outputs, kNone);
    plan.output_source_.assign(num_outputs, {false, kNone});
    plan.in_source_.resize(num_nodes);
    for (int node = 0; node < num_nodes; node++) {
        plan.in_source_[node].assign(tape.nodes[node].in.size(),
                                     {false, kNone});
    }
    const auto floats = [&](NodeId id) {
        return Moments::bytes(tape.shapes[id]) / sizeof(float);
    };

    std::vector<int> last_read(num_edges);
    for (NodeId id = 0; id < num_edges; id++) {
        bool saved = writer[id] != kNone && layer(writer[id]).saves_output();
        int last = writer[id] == kNone ? 0 : forward_step(writer[id]);
        for (const Read& read : readers[id]) {
            saved = saved || layer(read.node).saves_input();
            last = std::max(last, forward_step(read.node));
        }
        const bool kept =
            key.keep_edges || !outputs_of[id].empty() || (key.train && saved);
        last_read[plan.root_[id]] =
            std::max(last_read[plan.root_[id]], kept ? end : last);
    }
    std::vector<Lifetime> lifetimes;
    for (NodeId id = 0; id < num_edges; id++) {
        if (plan.root_[id] == id) {
            const int first_write =
                writer[id] == kNone ? 0 : forward_step(writer[id]);
            lifetimes.push_back({first_write,
                                 std::max(first_write, last_read[id]),
                                 floats(id), &plan.edge_slot_[id]});
        }
    }

    for (NodeId id = 0; key.train && id < num_edges; id++) {
        const bool is_input = plan.input_index_[id] != kNone;
        int num_sources = static_cast<int>(outputs_of[id].size());
        int first_step = num_sources > 0 ? output_step : kNone;
        for (auto read = readers[id].rbegin(); read != readers[id].rend();
             ++read) {
            if (plan.live_[read->node]) {
                const bool has_node_input = std::any_of(
                    tape.nodes[read->node].in.begin(),
                    tape.nodes[read->node].in.end(),
                    [&](NodeId in) { return plan.input_index_[in] == kNone; });
                DeltaSource& source = plan.in_source_[read->node][read->input];
                source.adds = num_sources > 0;
                if (source.adds || (is_input && has_node_input)) {
                    const int step = backward_step(read->node);
                    lifetimes.push_back(
                        {step, step, floats(id), &source.scratch});
                }
                if (num_sources++ == 0) {
                    first_step = backward_step(read->node);
                }
            }
        }
        if (num_sources == 0) {
            if (is_input) {
                plan.unread_inputs_.push_back(id);
            }
            continue;
        }
        const bool output_is_delta =
            num_sources == 1 && !is_input && outputs_of[id].size() == 1;
        if (!is_input) {
            lifetimes.push_back(
                {first_step, output_is_delta ? end : backward_step(writer[id]),
                 floats(id), &plan.delta_slot_[id]});
        }
        for (size_t n = 0; n < outputs_of[id].size() && !output_is_delta; n++) {
            const int i = outputs_of[id][n];
            plan.output_source_[i].adds = n > 0;
            lifetimes.push_back(
                {output_step, end, floats(id), &plan.output_slot_[i]});
        }
    }

    plan.slot_floats_ = assign_slots(std::move(lifetimes));
    for (int i = 0; i < num_outputs; i++) {
        if (plan.output_slot_[i] == kNone) {
            plan.output_slot_[i] = plan.delta_slot_[tape.outputs[i]];
        }
    }
    plan.saved_.resize(num_nodes);
    plan.tape_ = std::move(tape);
    plan.key_ = key;
    return plan;
}

bool Plan::is_view(int node) const {
    const NodeId out = tape_.nodes[node].out;
    return root_[out] != out;
}

std::string Plan::kernel(int node) const {
    return is_view(node) ? "view"
                         : tape_.nodes[node].layer->kernel(saved_[node]);
}

Moments Plan::edge(const BufferPool& pool, NodeId id) const {
    const NodeId root = root_[id];
    float* mu = pool[edge_slot_[root]].data() + offset_[id];
    return {mu, mu + tape_.shapes[root].size(), nullptr, tape_.shapes[id]};
}

MomentsDelta Plan::in_slot(const BufferPool& pool, int slot, NodeId id) const {
    float* dmu = pool[slot].data();
    const Shape& shape = tape_.shapes[id];
    return {dmu, dmu + shape.size(), shape};
}

MomentsDelta Plan::output_delta(const BufferPool& pool, size_t i) const {
    return in_slot(pool, output_slot_[i], tape_.outputs[i]);
}

MomentsDelta Plan::delta_of(
    const BufferPool& pool, NodeId id,
    const std::vector<MomentsDelta>& input_deltas) const {
    const int input = input_index_[id];
    return input != kNone ? input_deltas[input]
                          : in_slot(pool, delta_slot_[id], id);
}

void Plan::forward(Ctx& ctx, const BufferPool& pool) {
    for (size_t i = 0; i < tape_.nodes.size(); i++) {
        if (is_view(static_cast<int>(i))) {
            continue;
        }
        const TapeNode& node = tape_.nodes[i];
        std::vector<Moments> in;
        for (NodeId id : node.in) {
            in.push_back(edge(pool, id));
        }
        node.layer->forward(ctx, in, edge(pool, node.out), saved_[i]);
    }
}

namespace {

void add_to(Ctx& ctx, const MomentsDelta& sum, const MomentsDelta& part) {
    kern::add(ctx.provider, as_moments(sum), as_moments(part), as_moments(sum),
              ctx.stream);
}

}  // namespace

void Plan::backward(Ctx& ctx, const BufferPool& pool,
                    const std::vector<MomentsDelta>& input_deltas) {
    std::vector<bool> delta_is_read(tape_.shapes.size(), false);
    for (NodeId id : tape_.inputs) {
        delta_is_read[id] = !input_deltas.empty();
    }
    for (NodeId id : unread_inputs_) {
        if (delta_is_read[id]) {
            kern::zero(ctx.provider,
                       as_moments(delta_of(pool, id, input_deltas)),
                       ctx.stream);
        }
    }
    for (size_t i = 0; i < tape_.nodes.size(); i++) {
        const TapeNode& node = tape_.nodes[i];
        bool needs_dout = !node.layer->params().empty();
        for (NodeId id : node.in) {
            needs_dout = needs_dout || delta_is_read[id];
        }
        delta_is_read[node.out] = live_[i] && needs_dout;
    }

    for (size_t i = 0; i < tape_.outputs.size(); i++) {
        const NodeId id = tape_.outputs[i];
        if (output_slot_[i] == delta_slot_[id] || !delta_is_read[id]) {
            continue;
        }
        const MomentsDelta delta = delta_of(pool, id, input_deltas);
        if (output_source_[i].adds) {
            add_to(ctx, delta, output_delta(pool, i));
        } else {
            kern::copy(ctx.provider, as_moments(output_delta(pool, i)),
                       as_moments(delta), kern::dense_copy_layout(delta.shape),
                       ctx.stream);
        }
    }

    for (size_t i = tape_.nodes.size(); i-- > 0;) {
        const TapeNode& node = tape_.nodes[i];
        if (!live_[i]) {
            for (Param* param : node.layer->params()) {
                kern::zero(ctx.provider, param->delta.as_moments(), ctx.stream);
            }
            continue;
        }
        const MomentsDelta dout = delta_of(pool, node.out, input_deltas);
        const bool runs =
            std::any_of(node.in.begin(), node.in.end(),
                        [&](NodeId id) { return delta_is_read[id]; });
        if (runs) {
            std::vector<MomentsDelta> din;
            for (size_t k = 0; k < node.in.size(); k++) {
                const DeltaSource& source = in_source_[i][k];
                const NodeId id = node.in[k];
                const bool to_scratch = source.adds || !delta_is_read[id];
                din.push_back(to_scratch && source.scratch != kNone
                                  ? in_slot(pool, source.scratch, id)
                                  : delta_of(pool, id, input_deltas));
            }
            node.layer->backward(ctx, dout, din, saved_[i]);
            for (size_t k = 0; k < node.in.size(); k++) {
                if (in_source_[i][k].adds && delta_is_read[node.in[k]]) {
                    add_to(ctx, delta_of(pool, node.in[k], input_deltas),
                           din[k]);
                }
            }
        }
        node.layer->param_delta(ctx, dout, saved_[i]);
    }
}

}  // namespace stealth
