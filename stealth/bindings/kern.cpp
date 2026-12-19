// cutagi_stealth._kern: numpy access to the kern:: interface, for tests only.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "stealth/kern/moment_gemm.h"

namespace py = pybind11;

namespace stealth {
namespace {

using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

void require(bool ok, const char* what) {
    if (!ok) {
        throw std::invalid_argument(std::string("_kern: ") + what);
    }
}

Shape matrix_shape(const Array& x) {
    require(x.ndim() == 2, "expected a 2-D array");
    return {2, {static_cast<int>(x.shape(0)), static_cast<int>(x.shape(1))}};
}

Shape common_matrix_shape(const Array& x, const Array& y) {
    const Shape shape = matrix_shape(x);
    const Shape other = matrix_shape(y);
    require(shape.dims[0] == other.dims[0] && shape.dims[1] == other.dims[1],
            "paired arrays differ in shape");
    return shape;
}

Moments moments(Array& mu, Array& var) {
    const Shape shape = common_matrix_shape(mu, var);
    return {mu.mutable_data(), var.mutable_data(), nullptr, shape};
}

MomentsDelta moments_delta(Array& dmu, Array& dvar) {
    const Shape shape = common_matrix_shape(dmu, dvar);
    return {dmu.mutable_data(), dvar.mutable_data(), shape};
}

std::pair<Array, Array> moment_gemm_fwd(Array mu_a, Array var_a, Array mu_b,
                                        Array var_b,
                                        std::optional<Array> bias_mu,
                                        std::optional<Array> bias_var) {
    const MomentsView a = row_major(moments(mu_a, var_a));
    const MomentsView b = k_major_weight(moments(mu_b, var_b));
    require(a.layout.cols == b.layout.rows, "A and B disagree on K");
    require(bias_mu.has_value() == bias_var.has_value(),
            "bias needs both mean and variance");
    kern::GemmEpi epi;
    if (bias_mu) {
        require(bias_mu->size() == b.layout.cols &&
                    bias_var->size() == b.layout.cols,
                "bias size is not N");
        epi = {bias_mu->data(), bias_var->data()};
    }
    Array mu_z({a.layout.rows, b.layout.cols});
    Array var_z({a.layout.rows, b.layout.cols});
    kern::cpu::moment_gemm_fwd(a, b, row_major(moments(mu_z, var_z)), epi);
    return {mu_z, var_z};
}

std::pair<Array, Array> moment_gemm_bwd_in(Array dmu_z, Array dvar_z,
                                           Array mu_b) {
    const MomentsDeltaView dz = row_major(moments_delta(dmu_z, dvar_z));
    const Moments b_mean_only{mu_b.mutable_data(), nullptr, nullptr,
                              matrix_shape(mu_b)};
    const MomentsView b = k_major_weight(b_mean_only);
    require(dz.layout.cols == b.layout.cols, "dZ and B disagree on N");
    Array dmu_a({dz.layout.rows, b.layout.rows});
    Array dvar_a({dz.layout.rows, b.layout.rows});
    kern::cpu::moment_gemm_bwd_in(dz, b,
                                  row_major(moments_delta(dmu_a, dvar_a)));
    return {dmu_a, dvar_a};
}

std::pair<Array, Array> moment_gemm_bwd_par(Array mu_a, Array dmu_z,
                                            Array dvar_z, Array var_b) {
    const Moments a_mean_only{mu_a.mutable_data(), nullptr, nullptr,
                              matrix_shape(mu_a)};
    const Moments b_variance_only{nullptr, var_b.mutable_data(), nullptr,
                                  matrix_shape(var_b)};
    const MomentsView a = row_major(a_mean_only);
    const MomentsView b = k_major_weight(b_variance_only);
    const MomentsDeltaView dz = row_major(moments_delta(dmu_z, dvar_z));
    require(a.layout.rows == dz.layout.rows, "A and dZ disagree on M");
    require(a.layout.cols == b.layout.rows, "A and B disagree on K");
    require(dz.layout.cols == b.layout.cols, "dZ and B disagree on N");
    Array dmu_b({b.layout.cols, b.layout.rows});
    Array dvar_b({b.layout.cols, b.layout.rows});
    kern::cpu::moment_gemm_bwd_par(
        a, dz, b, k_major_weight(moments_delta(dmu_b, dvar_b)));
    return {dmu_b, dvar_b};
}

}  // namespace

void bind_kern(py::module_& m) {
    py::module_ kern = m.def_submodule("_kern");
    kern.def("moment_gemm_fwd", &moment_gemm_fwd, py::arg("mu_a"),
             py::arg("var_a"), py::arg("mu_b"), py::arg("var_b"),
             py::arg("bias_mu") = py::none(), py::arg("bias_var") = py::none());
    kern.def("moment_gemm_bwd_in", &moment_gemm_bwd_in, py::arg("dmu_z"),
             py::arg("dvar_z"), py::arg("mu_b"));
    kern.def("moment_gemm_bwd_par", &moment_gemm_bwd_par, py::arg("mu_a"),
             py::arg("dmu_z"), py::arg("dvar_z"), py::arg("var_b"));
}

}  // namespace stealth
