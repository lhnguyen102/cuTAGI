#include "stealth/layers/primitives.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <vector>

#include "numpy_arrays.h"

namespace py = pybind11;

namespace stealth {

void bind_primitives(py::module_& m) {
    py::class_<Add, Layer, std::shared_ptr<Add>>(m, "Add").def(py::init<>());
    py::class_<MulConst, Layer, std::shared_ptr<MulConst>>(m, "MulConst")
        .def(py::init<float>());
    py::class_<Reshape, Layer, std::shared_ptr<Reshape>>(m, "Reshape")
        .def(py::init([](const std::vector<int>& shape) {
            return std::make_shared<Reshape>(shape_from(shape));
        }));
    py::class_<Permute, Layer, std::shared_ptr<Permute>>(m, "Permute")
        .def(py::init<std::vector<int>>());
    py::class_<Slice, Layer, std::shared_ptr<Slice>>(m, "Slice")
        .def(py::init<int, int, int>());
    py::class_<Cat, Layer, std::shared_ptr<Cat>>(m, "Cat").def(py::init<int>());
}

}  // namespace stealth
