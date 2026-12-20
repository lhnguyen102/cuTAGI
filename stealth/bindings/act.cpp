#include "stealth/layers/act.h"

#include <pybind11/pybind11.h>

#include <memory>

namespace py = pybind11;

namespace stealth {

void bind_act(py::module_& m) {
    py::enum_<kern::Act>(m, "Act")
        .value("relu", kern::Act::kReLU)
        .value("leaky_relu", kern::Act::kLeakyReLU)
        .value("sigmoid", kern::Act::kSigmoid)
        .value("tanh", kern::Act::kTanh)
        .value("softplus", kern::Act::kSoftplus);
    py::class_<ElementwiseAct, Layer, std::shared_ptr<ElementwiseAct>>(
        m, "ElementwiseAct")
        .def(py::init<kern::Act>());
}

}  // namespace stealth
