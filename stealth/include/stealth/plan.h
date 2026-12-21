#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "stealth/buffer.h"
#include "stealth/layer.h"
#include "stealth/moments.h"
#include "stealth/tape.h"

namespace stealth {

// What a plan is built for. A net traces and builds a plan once per key.
struct PlanKey {
    std::vector<Shape> inputs;
    // false: forward only. There are no deltas, and edges are freed as soon as
    // no node reads them, unless keep_edges is set.
    bool train;
    // Every edge keeps its slot to the end of the plan, for Net::inspect.
    bool keep_edges = false;
};

bool operator==(const PlanKey& a, const PlanKey& b);

// Slots that plans place edges and deltas in. A net shares one pool between
// its plans, as only the plan of the last forward is used.
using BufferPool = std::vector<Buffer>;

// Runs a Tape. Each edge and each delta has a slot of the pool from the step
// that writes it to the last step that reads it, so later ones reuse it. The
// output of a view (Layer::view_offset) shares the slot of its input.
//
// The delta of an edge is the sum of the deltas that its readers give it,
// a net output counting as a reader: the first in backward order writes it,
// each later one is added, so the sum has a fixed order.
class Plan {
   public:
    // Throws std::invalid_argument if a layer with parameters runs at more
    // than one node.
    static Plan build(Tape tape, const PlanKey& key);

    const PlanKey& key() const { return key_; }
    const Tape& tape() const { return tape_; }

    // What the last forward ran at this node: a kern:: function, or "view".
    std::string kernel(int node) const;

    // Floats that each slot of the pool must hold.
    const std::vector<size_t>& slot_floats() const { return slot_floats_; }

    Moments edge(const BufferPool& pool, NodeId id) const;
    // The delta of the i-th output, which the caller writes. Train plans only.
    MomentsDelta output_delta(const BufferPool& pool, size_t i) const;

    // The caller writes the net inputs first.
    void forward(Ctx& ctx, const BufferPool& pool);

    // The caller writes the delta of every output first. input_deltas: one
    // per net input, written here, or empty: then no node computes a delta
    // that only net inputs need. Runs again with the same result, as it
    // changes no edge that a Saved points to and no output delta.
    void backward(Ctx& ctx, const BufferPool& pool,
                  const std::vector<MomentsDelta>& input_deltas);

   private:
    // Where a reader of an edge writes its part of the edge's delta.
    struct DeltaSource {
        bool adds;    // to the delta: an earlier reader in backward wrote it
        int scratch;  // slot it writes to instead of the delta; -1: none
    };

    MomentsDelta delta_of(const BufferPool& pool, NodeId id,
                          const std::vector<MomentsDelta>& input_deltas) const;
    MomentsDelta in_slot(const BufferPool& pool, int slot, NodeId id) const;
    bool is_view(int node) const;

    Tape tape_;
    PlanKey key_;
    std::vector<NodeId> root_;      // by edge: the edge whose slot it is in
    std::vector<size_t> offset_;    // by edge: its first element in root_
    std::vector<int> edge_slot_;    // by edge; -1 unless a root
    std::vector<int> delta_slot_;   // by edge; -1: net input, or no reader
    std::vector<int> output_slot_;  // by output: its delta
    std::vector<DeltaSource> output_source_;           // by output
    std::vector<std::vector<DeltaSource>> in_source_;  // by node, by input
    std::vector<int> input_index_;       // by edge: index of a net input, or -1
    std::vector<bool> live_;             // by node: a delta reaches its output
    std::vector<NodeId> unread_inputs_;  // net inputs no delta reaches
    std::vector<size_t> slot_floats_;
    std::vector<Saved> saved_;  // by node
};

}  // namespace stealth
