// cutagi_stealth.Net, Tracer and the parameter access every layer has.
#include "stealth/net.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "numpy_arrays.h"

namespace py = pybind11;

namespace stealth {
namespace {

void require_shape(const Array& x, const Shape& shape, const char* name) {
    if (!(shape_of(x) == shape)) {
        throw std::invalid_argument(std::string(name) +
                                    " does not have the expected shape");
    }
}

Param& param_named(Layer& layer, const std::string& name) {
    for (Param* param : layer.params()) {
        if (param->name == name) {
            return *param;
        }
    }
    throw std::invalid_argument("the layer has no parameter " + name);
}

void set_param(Layer& layer, const std::string& name, const Array& mu,
               const Array& var) {
    MomentsBuffer& value = param_named(layer, name).value;
    require_shape(mu, value.shape(), "mu");
    require_shape(var, value.shape(), "var");
    value.copy_from_host(mu.data(), var.data());
}

std::vector<std::pair<Array, Array>> forward(
    Net& net,
    const std::vector<std::pair<Array, std::optional<Array>>>& inputs) {
    std::vector<HostMoments> host_inputs;
    for (const auto& [mu, var] : inputs) {
        const Shape shape = shape_of(mu);
        if (var) {
            require_shape(*var, shape, "var_x");
        }
        host_inputs.push_back({mu.data(), var ? var->data() : nullptr, shape});
    }
    std::vector<std::pair<Array, Array>> outputs;
    for (const Moments& output : net.forward(host_inputs)) {
        outputs.push_back(to_numpy(net.provider(), output));
    }
    return outputs;
}

void observe(
    Net& net,
    const std::vector<std::pair<size_t, const ObservationModel*>>& models) {
    std::vector<Observation> observations;
    for (const auto& [output, model] : models) {
        observations.push_back({output, model});
    }
    net.observe(observations);
}

std::unique_ptr<Net> make_net(NamedLayers layers, const py::function& trace) {
    return std::make_unique<Net>(
        std::move(layers), [trace](const std::vector<Shape>& inputs) {
            py::list shapes;
            for (const Shape& shape : inputs) {
                shapes.append(py::tuple(py::cast(
                    std::vector<int>(shape.dims, shape.dims + shape.rank))));
            }
            return trace(shapes).cast<Tape>();
        });
}

void set_delta_z(Net& net, const Array& dmu_z, const Array& dvar_z) {
    const Shape shape = shape_of(dmu_z);
    require_shape(dvar_z, shape, "delta_var");
    net.set_delta_z(dmu_z.data(), dvar_z.data(), shape);
}

py::dict state_dict(const Net& net) {
    py::dict state_dict;
    for (const auto& [key, tensor] : net.state_dict()) {
        const Shape& shape = tensor.shape;
        Array values(std::vector<int>(shape.dims, shape.dims + shape.rank));
        std::copy(tensor.values.begin(), tensor.values.end(),
                  values.mutable_data());
        state_dict[py::str(key)] = values;
    }
    return state_dict;
}

void load_state_dict(Net& net, const py::dict& state_dict) {
    StateDict tensors;
    for (const auto& [key, value] : state_dict) {
        tensors.emplace_back(key.cast<std::string>(),
                             host_tensor(value.cast<Array>()));
    }
    net.load_state_dict(tensors);
}

py::dict graph(const Net& net) {
    const Graph graph = net.graph();
    py::list nodes;
    for (const GraphNode& node : graph.nodes) {
        py::dict entry;
        entry["id"] = node.id;
        entry["name"] = node.name;
        entry["layer"] = node.layer;
        entry["reads"] = node.reads;
        entry["shape"] = std::vector<int>(node.shape.dims,
                                          node.shape.dims + node.shape.rank);
        entry["kernel"] = node.kernel;
        entry["params"] = node.num_params;
        nodes.append(entry);
    }
    py::dict result;
    result["nodes"] = nodes;
    result["outputs"] = graph.outputs;
    return result;
}

}  // namespace

void bind_net(py::module_& m) {
    py::class_<Layer, std::shared_ptr<Layer>>(m, "Layer")
        .def("get_param",
             [](Layer& layer, const std::string& name) {
                 return to_numpy(param_named(layer, name).value);
             })
        .def("set_param", &set_param)
        .def("get_param_delta", [](Layer& layer, const std::string& name) {
            return to_numpy(param_named(layer, name).delta);
        });

    py::class_<Tape>(m, "Tape");

    py::class_<Tracer>(m, "Tracer")
        .def(py::init<>())
        .def("input",
             [](Tracer& tracer, const std::vector<int>& shape) {
                 return tracer.input(shape_from(shape));
             })
        .def("call", &Tracer::call)
        .def("shape",
             [](const Tracer& tracer, NodeId id) {
                 const Shape& shape = tracer.shape(id);
                 return py::tuple(py::cast(
                     std::vector<int>(shape.dims, shape.dims + shape.rank)));
             })
        .def("output", &Tracer::output)
        .def("finish", &Tracer::finish);

    py::class_<Net>(m, "Net")
        .def(py::init(&make_net))
        .def("to_device",
             [](Net& net, const std::string& device) {
                 net.to(provider_for(device));
             })
        .def("train", &Net::train)
        .def("eval", &Net::eval)
        .def_readwrite("input_state_update", &Net::input_state_update)
        .def_readwrite("keep_edges", &Net::keep_edges)
        .def_property_readonly("debug_plan_builds", &Net::debug_plan_builds)
        .def_property_readonly("debug_buffer_bytes", &Net::debug_buffer_bytes)
        .def("forward", &forward)
        .def("observe",
             py::overload_cast<const ObservationModel&>(&Net::observe))
        .def("observe", &observe)
        .def("set_delta_z", &set_delta_z)
        .def("backward", &Net::backward)
        .def("input_delta",
             [](const Net& net) {
                 std::vector<std::pair<Array, Array>> deltas;
                 for (const MomentsDelta& delta : net.input_delta()) {
                     deltas.push_back(
                         to_numpy(net.provider(), as_moments(delta)));
                 }
                 return deltas;
             })
        .def("step", &Net::step)
        .def("graph", &graph)
        .def("inspect",
             [](const Net& net, const std::string& name) {
                 return to_numpy(net.provider(), net.inspect(name));
             })
        .def("set_cap_factor", &Net::set_cap_factor)
        .def("set_var_decay", &Net::set_var_decay)
        .def("state_dict", &state_dict)
        .def("load_state_dict", &load_state_dict);
}

}  // namespace stealth
