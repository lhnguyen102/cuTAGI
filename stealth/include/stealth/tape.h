#pragma once

#include <memory>
#include <vector>

#include "stealth/layer.h"
#include "stealth/moments.h"

namespace stealth {

// An edge of a traced graph: a net input or the output of a node.
using NodeId = int;

struct TapeNode {
    std::shared_ptr<Layer> layer;
    std::vector<NodeId> in;
    NodeId out;
};

// The layer calls of one forward pass. Nodes are in call order, so a node
// reads only edges written before it.
struct Tape {
    std::vector<Shape> shapes;  // of each edge, by NodeId
    std::vector<NodeId> inputs;
    std::vector<NodeId> outputs;
    std::vector<TapeNode> nodes;
};

// Records layer calls into a Tape. An unknown NodeId throws std::out_of_range.
class Tracer {
   public:
    NodeId input(const Shape& shape);

    // Throws std::invalid_argument if the layer does not accept the inputs.
    NodeId call(std::shared_ptr<Layer> layer, const std::vector<NodeId>& in);

    void output(NodeId id);

    // Leaves the tracer empty.
    Tape finish();

   private:
    const Shape& shape_of(NodeId id) const;
    NodeId add_edge(const Shape& shape);

    Tape tape_;
};

}  // namespace stealth
