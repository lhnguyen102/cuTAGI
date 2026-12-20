#pragma once

#include <cstddef>
#include <vector>

#include "stealth/buffer.h"
#include "stealth/layer.h"
#include "stealth/moments.h"
#include "stealth/tape.h"

namespace stealth {

// What a plan is built for. A net traces and builds a plan once per key.
struct PlanKey {
    std::vector<Shape> inputs;
    // false: forward only. Edges are freed as soon as no node reads them,
    // and there are no deltas.
    bool train;
};

bool operator==(const PlanKey& a, const PlanKey& b);

// Slots that plans place edges and deltas in. A net shares one pool between
// its plans, as only the plan of the last forward is used.
using BufferPool = std::vector<Buffer>;

// Runs a Tape. Each edge and each delta has a slot of the pool from the step
// that writes it to the last step that reads it, so later ones reuse it.
class Plan {
   public:
    // Throws std::invalid_argument if an edge is read more than once
    // (fan-out), counting the net outputs as a read.
    static Plan build(Tape tape, const PlanKey& key);

    const PlanKey& key() const { return key_; }
    const Tape& tape() const { return tape_; }

    // Floats that each slot of the pool must hold.
    const std::vector<size_t>& slot_floats() const { return slot_floats_; }

    Moments edge(const BufferPool& pool, NodeId id) const;
    // Only for an output or an edge between two nodes, in a train plan.
    MomentsDelta delta(const BufferPool& pool, NodeId id) const;

    // The caller writes the net inputs first.
    void forward(Ctx& ctx, const BufferPool& pool);

    // The caller writes the delta of each output first. Writes one delta per
    // net input into input_deltas; if it is empty, a node that reads only net
    // inputs skips backward. Runs again with the same result, as it changes
    // no edge that a Saved points to and no output delta.
    void backward(Ctx& ctx, const BufferPool& pool,
                  const std::vector<MomentsDelta>& input_deltas);

   private:
    Tape tape_;
    PlanKey key_;
    std::vector<int> edge_slot_;   // by NodeId
    std::vector<int> delta_slot_;  // by NodeId; -1: no delta
    std::vector<size_t> slot_floats_;
    std::vector<Saved> saved_;  // by node
};

}  // namespace stealth
