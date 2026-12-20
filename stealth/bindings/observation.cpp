#include "stealth/observation.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <vector>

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
    py::class_<Hrc, ObservationModel>(m, "Hrc").def(py::init(
        [](int num_classes, const Array& labels, const Array& var_obs) {
            return Hrc(num_classes, host_tensor(labels), host_tensor(var_obs));
        }));
    m.def("hrc_num_levels", &hrc_num_levels);
    m.def("hrc_path_units", [](int num_classes, const Array& labels) {
        std::vector<py::ssize_t> shape(labels.shape(),
                                       labels.shape() + labels.ndim());
        shape.push_back(hrc_num_levels(num_classes));
        const std::vector<int> units =
            hrc_path_units(num_classes, host_tensor(labels));
        py::array_t<int> ids(shape);
        std::copy(units.begin(), units.end(), ids.mutable_data());
        return ids;
    });
}

}  // namespace stealth
