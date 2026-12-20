// cutagi_stealth.Net and the parameter access every layer has.
#include "stealth/net.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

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

std::pair<Array, Array> forward(Net& net, const Array& mu_x,
                                const std::optional<Array>& var_x) {
    const Shape shape = shape_of(mu_x);
    if (var_x) {
        require_shape(*var_x, shape, "var_x");
    }
    return to_numpy(
        net.forward(mu_x.data(), var_x ? var_x->data() : nullptr, shape));
}

void set_delta_z(Net& net, const Array& dmu_z, const Array& dvar_z) {
    const Shape shape = shape_of(dmu_z);
    require_shape(dvar_z, shape, "delta_var");
    net.set_delta_z(dmu_z.data(), dvar_z.data(), shape);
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

    py::class_<Net>(m, "Net")
        .def(py::init<std::vector<std::shared_ptr<Layer>>>())
        .def("to_device",
             [](Net& net, const std::string& device) {
                 net.to(provider_for(device));
             })
        .def_readwrite("input_state_update", &Net::input_state_update)
        .def("forward", &forward)
        .def("set_delta_z", &set_delta_z)
        .def("backward", &Net::backward)
        .def("input_delta",
             [](const Net& net) { return to_numpy(net.input_delta()); });
}

}  // namespace stealth
