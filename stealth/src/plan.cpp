#include "stealth/plan.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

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
    return a.inputs == b.inputs && a.train == b.train;
}

Plan Plan::build(Tape tape, const PlanKey& key) {
    const int num_nodes = static_cast<int>(tape.nodes.size());
    const int num_edges = static_cast<int>(tape.shapes.size());
    const int end = 2 * num_nodes + 2;
    const auto forward_step = [](int node) { return node + 1; };
    const auto backward_step = [&](int node) {
        return 2 * num_nodes + 1 - node;
    };

    std::vector<int> writer(num_edges, kNone);
    std::vector<int> reader(num_edges, kNone);
    std::vector<bool> is_output(num_edges, false);
    const auto require_first_read = [&](NodeId id) {
        if (reader[id] != kNone || is_output[id]) {
            throw std::invalid_argument("Plan: edge #" + std::to_string(id) +
                                        " is read more than once (fan-out)");
        }
    };
    for (int node = 0; node < num_nodes; node++) {
        writer[tape.nodes[node].out] = node;
        for (NodeId id : tape.nodes[node].in) {
            require_first_read(id);
            reader[id] = node;
        }
    }
    for (NodeId id : tape.outputs) {
        require_first_read(id);
        is_output[id] = true;
    }

    Plan plan;
    plan.edge_slot_.assign(num_edges, kNone);
    plan.delta_slot_.assign(num_edges, kNone);
    const auto floats = [&](NodeId id) {
        return Moments::bytes(tape.shapes[id]) / sizeof(float);
    };
    const auto layer = [&](int node) -> const Layer& {
        return *tape.nodes[node].layer;
    };
    std::vector<Lifetime> lifetimes;
    for (NodeId id = 0; id < num_edges; id++) {
        const int first_write =
            writer[id] == kNone ? 0 : forward_step(writer[id]);
        const bool saved =
            key.train &&
            ((reader[id] != kNone && layer(reader[id]).saves_input()) ||
             (writer[id] != kNone && layer(writer[id]).saves_output()));
        const int last_read = is_output[id] || saved ? end
                              : reader[id] != kNone  ? forward_step(reader[id])
                                                     : first_write;
        lifetimes.push_back(
            {first_write, last_read, floats(id), &plan.edge_slot_[id]});
    }

    for (NodeId id = 0; key.train && id < num_edges; id++) {
        if (is_output[id]) {
            lifetimes.push_back(
                {num_nodes + 1, end, floats(id), &plan.delta_slot_[id]});
        } else if (reader[id] != kNone && writer[id] != kNone) {
            lifetimes.push_back({backward_step(reader[id]),
                                 backward_step(writer[id]), floats(id),
                                 &plan.delta_slot_[id]});
        }
    }

    plan.slot_floats_ = assign_slots(std::move(lifetimes));
    plan.saved_.resize(num_nodes);
    plan.tape_ = std::move(tape);
    plan.key_ = key;
    return plan;
}

Moments Plan::edge(const BufferPool& pool, NodeId id) const {
    float* mu = pool[edge_slot_[id]].data();
    const Shape& shape = tape_.shapes[id];
    return {mu, mu + shape.size(), nullptr, shape};
}

MomentsDelta Plan::delta(const BufferPool& pool, NodeId id) const {
    float* dmu = pool[delta_slot_[id]].data();
    const Shape& shape = tape_.shapes[id];
    return {dmu, dmu + shape.size(), shape};
}

void Plan::forward(Ctx& ctx, const BufferPool& pool) {
    for (size_t i = 0; i < tape_.nodes.size(); i++) {
        const TapeNode& node = tape_.nodes[i];
        std::vector<Moments> in;
        for (NodeId id : node.in) {
            in.push_back(edge(pool, id));
        }
        node.layer->forward(ctx, in, edge(pool, node.out), saved_[i]);
    }
}

void Plan::backward(Ctx& ctx, const BufferPool& pool,
                    const std::vector<MomentsDelta>& input_deltas) {
    for (size_t i = tape_.nodes.size(); i-- > 0;) {
        const TapeNode& node = tape_.nodes[i];
        if (delta_slot_[node.out] == kNone) {
            continue;  // neither a node nor the caller reads the output
        }
        const MomentsDelta dout = delta(pool, node.out);
        std::vector<MomentsDelta> din;
        for (NodeId id : node.in) {
            if (delta_slot_[id] != kNone) {
                din.push_back(delta(pool, id));
            } else if (!input_deltas.empty()) {
                const auto input =
                    std::find(tape_.inputs.begin(), tape_.inputs.end(), id);
                din.push_back(input_deltas[input - tape_.inputs.begin()]);
            }
        }
        if (din.size() == node.in.size()) {
            node.layer->backward(ctx, dout, din, saved_[i]);
        }
        node.layer->param_delta(ctx, dout, saved_[i]);
    }
}

}  // namespace stealth
