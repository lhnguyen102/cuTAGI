#include "stealth/layers/linear.h"

#include <pybind11/pybind11.h>

#include <memory>
#include <string>

namespace py = pybind11;

namespace stealth {

void bind_linear(py::module_& m) {
    py::class_<Linear, Layer, std::shared_ptr<Linear>>(m, "Linear")
        .def(py::init<int, int, bool, float, float, const std::string&>());
}

}  // namespace stealth
