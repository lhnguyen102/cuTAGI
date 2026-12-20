#include "stealth/tape.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace stealth {

const Shape& Tracer::shape_of(NodeId id) const {
    if (id < 0 || static_cast<size_t>(id) >= tape_.shapes.size()) {
        throw std::out_of_range("Tracer: no edge #" + std::to_string(id));
    }
    return tape_.shapes[id];
}

NodeId Tracer::add_edge(const Shape& shape) {
    tape_.shapes.push_back(shape);
    return static_cast<NodeId>(tape_.shapes.size() - 1);
}

NodeId Tracer::input(const Shape& shape) {
    const NodeId id = add_edge(shape);
    tape_.inputs.push_back(id);
    return id;
}

NodeId Tracer::call(std::shared_ptr<Layer> layer,
                    const std::vector<NodeId>& in) {
    std::vector<Shape> in_shapes;
    for (NodeId id : in) {
        in_shapes.push_back(shape_of(id));
    }
    const NodeId out = add_edge(layer->out_shape(in_shapes));
    tape_.nodes.push_back({std::move(layer), in, out});
    return out;
}

void Tracer::output(NodeId id) {
    shape_of(id);
    tape_.outputs.push_back(id);
}

Tape Tracer::finish() { return std::exchange(tape_, Tape{}); }

}  // namespace stealth
