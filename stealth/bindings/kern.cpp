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
#include "stealth/tune/moment_gemm.h"
#include "stealth/tune/registry.h"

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

tune::Tuner& tuner() {
    static tune::Tuner tuner;
    return tuner;
}

// The named Cfg. Without a name: what pick() tunes for CUDA; the CPU has none.
template <class Pick>
kern::Cfg resolve_cfg(const std::optional<std::string>& name,
                      kern::Provider provider, const Pick& pick) {
    if (!name) {
        return provider == kern::Provider::kCuda ? pick() : kern::Cfg{};
    }
    for (const kern::Cfg& cfg : tune::kMomentGemmCfgs) {
        if (tune::cfg_name(cfg) == *name) {
            return cfg;
        }
    }
    throw std::invalid_argument("_kern: unknown cfg " + *name);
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
                                        const std::string& device,
                                        const std::optional<std::string>& cfg) {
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
    const MomentsView a = row_major(
        Moments{staging.input(mu_a), staging.input(var_a), nullptr, shape_a});
    const MomentsView b = k_major_weight(
        Moments{staging.input(mu_b), staging.input(var_b), nullptr, shape_b});
    const MomentsView z =
        row_major(Moments{staging.output(mu_z), staging.output(var_z), nullptr,
                          matrix_shape(mu_z)});
    Workspace workspace;
    kern::moment_gemm_fwd(provider, a, b, z, epi,
                          resolve_cfg(cfg, provider,
                                      [&] {
                                          return tune::pick_moment_gemm_fwd(
                                              tuner(), a, b, z.layout, epi);
                                      }),
                          workspace);
    staging.download_outputs();
    return {mu_z, var_z};
}

std::pair<Array, Array> moment_gemm_bwd_in(
    Array dmu_z, Array dvar_z, Array mu_b, const std::string& device,
    const std::optional<std::string>& cfg) {
    const kern::Provider provider = provider_for(device);
    const Shape shape_z = common_matrix_shape(dmu_z, dvar_z);
    const Shape shape_b = matrix_shape(mu_b);
    require(shape_z.dims[1] == shape_b.dims[0], "dZ and B disagree on N");

    Staging staging(provider);
    Array dmu_a({shape_z.dims[0], shape_b.dims[1]});
    Array dvar_a({shape_z.dims[0], shape_b.dims[1]});
    const MomentsDeltaView dz = row_major(
        MomentsDelta{staging.input(dmu_z), staging.input(dvar_z), shape_z});
    const MomentsView b =
        k_major_weight(Moments{staging.input(mu_b), nullptr, nullptr, shape_b});
    const MomentsDeltaView da = row_major(MomentsDelta{
        staging.output(dmu_a), staging.output(dvar_a), matrix_shape(dmu_a)});
    Workspace workspace;
    kern::moment_gemm_bwd_in(
        provider, dz, b, da,
        resolve_cfg(cfg, provider,
                    [&] {
                        return tune::pick_moment_gemm_bwd_in(tuner(), dz, b,
                                                             da.layout);
                    }),
        workspace);
    staging.download_outputs();
    return {dmu_a, dvar_a};
}

std::pair<Array, Array> moment_gemm_bwd_par(
    Array mu_a, Array dmu_z, Array dvar_z, Array var_b,
    const std::string& device, const std::optional<std::string>& cfg) {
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
    const MomentsView a =
        row_major(Moments{staging.input(mu_a), nullptr, nullptr, shape_a});
    const MomentsDeltaView dz = row_major(
        MomentsDelta{staging.input(dmu_z), staging.input(dvar_z), shape_z});
    const MomentsView b = k_major_weight(
        Moments{nullptr, staging.input(var_b), nullptr, shape_b});
    const MomentsDeltaView db = k_major_weight(
        MomentsDelta{staging.output(dmu_b), staging.output(dvar_b), shape_b});
    Workspace workspace;
    kern::moment_gemm_bwd_par(
        provider, a, dz, b, db,
        resolve_cfg(cfg, provider,
                    [&] {
                        return tune::pick_moment_gemm_bwd_par(tuner(), a, dz, b,
                                                              db.layout);
                    }),
        workspace);
    staging.download_outputs();
    return {dmu_b, dvar_b};
}

// Mean milliseconds per call of one CUDA op on zero inputs, and the Cfg used.
std::pair<double, std::string> moment_gemm_ms_per_call(
    const std::string& op, int M, int N, int K, int num_calls,
    const std::optional<std::string>& cfg_name) {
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
    const MomentsView a =
        row_major(Moments{zeros(shape_a), zeros(shape_a), nullptr, shape_a});
    const MomentsView b = k_major_weight(
        Moments{zeros(shape_b), zeros(shape_b), nullptr, shape_b});
    const MomentsView z =
        row_major(Moments{zeros(shape_z), zeros(shape_z), nullptr, shape_z});
    const MomentsDeltaView da{a.mu, a.var, a.layout};
    const MomentsDeltaView dz{z.mu, z.var, z.layout};
    const MomentsDeltaView db =
        k_major_weight(MomentsDelta{zeros(shape_b), zeros(shape_b), shape_b});

    Workspace workspace;
    const auto pick = [&] {
        if (op == "fwd") {
            return tune::pick_moment_gemm_fwd(tuner(), a, b, z.layout, {});
        }
        if (op == "bwd_in") {
            return tune::pick_moment_gemm_bwd_in(tuner(), dz, b, da.layout);
        }
        return tune::pick_moment_gemm_bwd_par(tuner(), a, dz, b, db.layout);
    };
    require(op == "fwd" || op == "bwd_in" || op == "bwd_par",
            "op is fwd, bwd_in or bwd_par");
    const kern::Cfg cfg = resolve_cfg(cfg_name, kern::Provider::kCuda, pick);
    const auto call = [&] {
        if (op == "fwd") {
            kern::cuda::moment_gemm_fwd(a, b, z, {}, cfg, workspace);
        } else if (op == "bwd_in") {
            kern::cuda::moment_gemm_bwd_in(dz, b, da, cfg, workspace);
        } else {
            kern::cuda::moment_gemm_bwd_par(a, dz, b, db, cfg, workspace);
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
    return {elapsed.count() / num_calls, tune::cfg_name(cfg)};
}

// The first one is the default.
std::vector<std::string> moment_gemm_cfgs() {
    std::vector<std::string> names;
    for (const kern::Cfg& cfg : tune::kMomentGemmCfgs) {
        names.push_back(tune::cfg_name(cfg));
    }
    return names;
}

}  // namespace

void bind_kern(py::module_& m) {
    py::module_ kern = m.def_submodule("_kern");
    kern.def("moment_gemm_fwd", &moment_gemm_fwd, py::arg("mu_a"),
             py::arg("var_a"), py::arg("mu_b"), py::arg("var_b"),
             py::arg("bias_mu") = py::none(), py::arg("bias_var") = py::none(),
             py::kw_only(), py::arg("device"), py::arg("cfg") = py::none());
    kern.def("moment_gemm_bwd_in", &moment_gemm_bwd_in, py::arg("dmu_z"),
             py::arg("dvar_z"), py::arg("mu_b"), py::kw_only(),
             py::arg("device"), py::arg("cfg") = py::none());
    kern.def("moment_gemm_bwd_par", &moment_gemm_bwd_par, py::arg("mu_a"),
             py::arg("dmu_z"), py::arg("dvar_z"), py::arg("var_b"),
             py::kw_only(), py::arg("device"), py::arg("cfg") = py::none());
    kern.def("moment_gemm_ms_per_call", &moment_gemm_ms_per_call, py::arg("op"),
             py::arg("M"), py::arg("N"), py::arg("K"), py::arg("num_calls"),
             py::kw_only(), py::arg("cfg") = py::none());
    kern.def("moment_gemm_cfgs", &moment_gemm_cfgs);
}

}  // namespace stealth
