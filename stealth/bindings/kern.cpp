// cutagi_stealth._kern: access to the kern:: interface, for tests and
// benchmarks.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "stealth/cuda_check.h"
#include "stealth/kern/provider.h"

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

kern::Provider provider_for(const std::string& device) {
    require(device == "cpu" || device == "cuda", "device is cpu or cuda");
    return device == "cuda" ? kern::Provider::kCuda : kern::Provider::kCpu;
}

struct CudaFree {
    void operator()(float* ptr) const { cudaFree(ptr); }
};
using CudaBuffer = std::unique_ptr<float, CudaFree>;

CudaBuffer cuda_buffer(size_t bytes) {
    float* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, bytes), "_kern: cudaMalloc");
    return CudaBuffer(ptr);
}

// Gives a kernel pointers to numpy arrays where its provider can read them:
// the arrays themselves for the CPU, device copies for CUDA.
class Staging {
   public:
    explicit Staging(kern::Provider provider) : provider_(provider) {}

    float* input(Array& x) {
        if (provider_ == kern::Provider::kCpu) {
            return x.mutable_data();
        }
        float* ptr = allocate(x.nbytes());
        check_cuda(
            cudaMemcpy(ptr, x.data(), x.nbytes(), cudaMemcpyHostToDevice),
            "_kern: upload");
        return ptr;
    }

    float* output(Array& x) {
        if (provider_ == kern::Provider::kCpu) {
            return x.mutable_data();
        }
        float* ptr = allocate(x.nbytes());
        // All bytes 0xff = NaN, so an element the kernel skips fails the test.
        check_cuda(cudaMemset(ptr, 0xff, x.nbytes()), "_kern: memset");
        outputs_.push_back({&x, ptr});
        return ptr;
    }

    void download_outputs() {
        for (const auto& [array, ptr] : outputs_) {
            check_cuda(cudaMemcpy(array->mutable_data(), ptr, array->nbytes(),
                                  cudaMemcpyDeviceToHost),
                       "_kern: download");
        }
    }

   private:
    float* allocate(size_t bytes) {
        buffers_.push_back(cuda_buffer(bytes));
        return buffers_.back().get();
    }

    kern::Provider provider_;
    std::vector<CudaBuffer> buffers_;
    std::vector<std::pair<Array*, float*>> outputs_;
};

std::pair<Array, Array> moment_gemm_fwd(Array mu_a, Array var_a, Array mu_b,
                                        Array var_b,
                                        std::optional<Array> bias_mu,
                                        std::optional<Array> bias_var,
                                        const std::string& device) {
    const kern::Provider provider = provider_for(device);
    const Shape shape_a = common_matrix_shape(mu_a, var_a);
    const Shape shape_b = common_matrix_shape(mu_b, var_b);
    const int M = shape_a.dims[0];
    const int N = shape_b.dims[0];
    require(shape_a.dims[1] == shape_b.dims[1], "A and B disagree on K");
    require(bias_mu.has_value() == bias_var.has_value(),
            "bias needs both mean and variance");

    Staging staging(provider);
    kern::GemmEpi epi;
    if (bias_mu) {
        require(bias_mu->size() == N && bias_var->size() == N,
                "bias size is not N");
        epi = {staging.input(*bias_mu), staging.input(*bias_var)};
    }
    Array mu_z({M, N});
    Array var_z({M, N});
    kern::moment_gemm_fwd(
        provider,
        row_major(Moments{staging.input(mu_a), staging.input(var_a), nullptr,
                          shape_a}),
        k_major_weight(Moments{staging.input(mu_b), staging.input(var_b),
                               nullptr, shape_b}),
        row_major(Moments{staging.output(mu_z), staging.output(var_z), nullptr,
                          matrix_shape(mu_z)}),
        epi);
    staging.download_outputs();
    return {mu_z, var_z};
}

std::pair<Array, Array> moment_gemm_bwd_in(Array dmu_z, Array dvar_z,
                                           Array mu_b,
                                           const std::string& device) {
    const kern::Provider provider = provider_for(device);
    const Shape shape_z = common_matrix_shape(dmu_z, dvar_z);
    const Shape shape_b = matrix_shape(mu_b);
    require(shape_z.dims[1] == shape_b.dims[0], "dZ and B disagree on N");

    Staging staging(provider);
    Array dmu_a({shape_z.dims[0], shape_b.dims[1]});
    Array dvar_a({shape_z.dims[0], shape_b.dims[1]});
    kern::moment_gemm_bwd_in(
        provider,
        row_major(
            MomentsDelta{staging.input(dmu_z), staging.input(dvar_z), shape_z}),
        k_major_weight(Moments{staging.input(mu_b), nullptr, nullptr, shape_b}),
        row_major(MomentsDelta{staging.output(dmu_a), staging.output(dvar_a),
                               matrix_shape(dmu_a)}));
    staging.download_outputs();
    return {dmu_a, dvar_a};
}

std::pair<Array, Array> moment_gemm_bwd_par(Array mu_a, Array dmu_z,
                                            Array dvar_z, Array var_b,
                                            const std::string& device) {
    const kern::Provider provider = provider_for(device);
    const Shape shape_a = matrix_shape(mu_a);
    const Shape shape_z = common_matrix_shape(dmu_z, dvar_z);
    const Shape shape_b = matrix_shape(var_b);
    require(shape_a.dims[0] == shape_z.dims[0], "A and dZ disagree on M");
    require(shape_a.dims[1] == shape_b.dims[1], "A and B disagree on K");
    require(shape_z.dims[1] == shape_b.dims[0], "dZ and B disagree on N");

    Staging staging(provider);
    Array dmu_b({shape_b.dims[0], shape_b.dims[1]});
    Array dvar_b({shape_b.dims[0], shape_b.dims[1]});
    kern::moment_gemm_bwd_par(
        provider,
        row_major(Moments{staging.input(mu_a), nullptr, nullptr, shape_a}),
        row_major(
            MomentsDelta{staging.input(dmu_z), staging.input(dvar_z), shape_z}),
        k_major_weight(
            Moments{nullptr, staging.input(var_b), nullptr, shape_b}),
        k_major_weight(MomentsDelta{staging.output(dmu_b),
                                    staging.output(dvar_b), shape_b}));
    staging.download_outputs();
    return {dmu_b, dvar_b};
}

// Mean milliseconds per call of one CUDA op on zero inputs.
double moment_gemm_ms_per_call(const std::string& op, int M, int N, int K,
                               int num_calls) {
    const Shape shape_a{2, {M, K}};
    const Shape shape_b{2, {N, K}};
    const Shape shape_z{2, {M, N}};
    std::vector<CudaBuffer> buffers;
    const auto zeros = [&](const Shape& shape) {
        const size_t bytes = shape.size() * sizeof(float);
        buffers.push_back(cuda_buffer(bytes));
        check_cuda(cudaMemset(buffers.back().get(), 0, bytes), "_kern: memset");
        return buffers.back().get();
    };
    const Moments a{zeros(shape_a), zeros(shape_a), nullptr, shape_a};
    const Moments b{zeros(shape_b), zeros(shape_b), nullptr, shape_b};
    const Moments z{zeros(shape_z), zeros(shape_z), nullptr, shape_z};
    const MomentsDelta da{a.mu, a.var, shape_a};
    const MomentsDelta dz{z.mu, z.var, shape_z};
    const MomentsDelta db{zeros(shape_b), zeros(shape_b), shape_b};

    const auto call = [&] {
        if (op == "fwd") {
            kern::cuda::moment_gemm_fwd(row_major(a), k_major_weight(b),
                                        row_major(z), {});
        } else if (op == "bwd_in") {
            kern::cuda::moment_gemm_bwd_in(row_major(dz), k_major_weight(b),
                                           row_major(da));
        } else {
            require(op == "bwd_par", "op is fwd, bwd_in or bwd_par");
            kern::cuda::moment_gemm_bwd_par(row_major(a), row_major(dz),
                                            k_major_weight(b),
                                            k_major_weight(db));
        }
    };
    call();
    check_cuda(cudaDeviceSynchronize(), "_kern: warmup");
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < num_calls; i++) {
        call();
    }
    check_cuda(cudaDeviceSynchronize(), "_kern: timing");
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - begin;
    return elapsed.count() / num_calls;
}

}  // namespace

void bind_kern(py::module_& m) {
    py::module_ kern = m.def_submodule("_kern");
    kern.def("moment_gemm_fwd", &moment_gemm_fwd, py::arg("mu_a"),
             py::arg("var_a"), py::arg("mu_b"), py::arg("var_b"),
             py::arg("bias_mu") = py::none(), py::arg("bias_var") = py::none(),
             py::kw_only(), py::arg("device"));
    kern.def("moment_gemm_bwd_in", &moment_gemm_bwd_in, py::arg("dmu_z"),
             py::arg("dvar_z"), py::arg("mu_b"), py::kw_only(),
             py::arg("device"));
    kern.def("moment_gemm_bwd_par", &moment_gemm_bwd_par, py::arg("mu_a"),
             py::arg("dmu_z"), py::arg("dvar_z"), py::arg("var_b"),
             py::kw_only(), py::arg("device"));
    kern.def("moment_gemm_ms_per_call", &moment_gemm_ms_per_call, py::arg("op"),
             py::arg("M"), py::arg("N"), py::arg("K"), py::arg("num_calls"));
}

}  // namespace stealth
