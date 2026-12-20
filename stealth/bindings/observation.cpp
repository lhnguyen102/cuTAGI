#include "stealth/observation.h"

#include <pybind11/pybind11.h>

#include "numpy_arrays.h"

namespace py = pybind11;

namespace stealth {

void bind_observation(py::module_& m) {
    py::class_<ObservationModel>(m, "ObservationModel");
    py::class_<Gaussian, ObservationModel>(m, "Gaussian")
        .def(py::init([](const Array& y, const Array& var_obs) {
            return Gaussian(host_tensor(y), host_tensor(var_obs));
        }));
    py::class_<Heteroscedastic, ObservationModel>(m, "Heteroscedastic")
        .def(py::init(
            [](const Array& y) { return Heteroscedastic(host_tensor(y)); }));
    py::class_<FromGrad, ObservationModel>(m, "FromGrad")
        .def(py::init([](const Array& grad, const Array& fisher) {
            return FromGrad(host_tensor(grad), host_tensor(fisher));
        }));
}

}  // namespace stealth
