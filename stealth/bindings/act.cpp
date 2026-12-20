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
        .value("softplus", kern::Act::kSoftplus)
        .value("mixture_relu", kern::Act::kMixtureReLU)
        .value("mixture_sigmoid", kern::Act::kMixtureSigmoid)
        .value("mixture_tanh", kern::Act::kMixtureTanh)
        .value("even_exp", kern::Act::kEvenExp);
    py::class_<ElementwiseAct, Layer, std::shared_ptr<ElementwiseAct>>(
        m, "ElementwiseAct")
        .def(py::init<kern::Act>());
    py::enum_<kern::RowAct>(m, "RowAct")
        .value("softmax", kern::RowAct::kSoftmax)
        .value("remax", kern::RowAct::kRemax)
        .value("closed_form_softmax", kern::RowAct::kClosedFormSoftmax);
    py::class_<RowwiseAct, Layer, std::shared_ptr<RowwiseAct>>(m, "RowwiseAct")
        .def(py::init<kern::RowAct>());
}

}  // namespace stealth
