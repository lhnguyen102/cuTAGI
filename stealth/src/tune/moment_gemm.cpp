#include "stealth/tune/moment_gemm.h"

#include "stealth/cuda_check.h"

namespace stealth::tune {
namespace {

int device_sm() {
    int device = 0;
    int major = 0;
    int minor = 0;
    check_cuda(cudaGetDevice(&device), "device_sm");
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                      device),
               "device_sm");
    check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                      device),
               "device_sm");
    return 10 * major + minor;
}

OpKey key_for(Op op, int M, const MatrixLayout& b) {
    const Layout layout_b =
        b.col_stride == 1 ? Layout::kRowMajor : Layout::kKMajor;
    return {op, M, b.cols, b.rows, layout_b, DType::kFp32, device_sm()};
}

// launch(cfg, mu, var, layout, workspace) starts the op with that output.
template <class Launch>
kern::Cfg pick(Tuner& tuner, const OpKey& key, const MatrixLayout& output,
               Stream stream, const Launch& launch) {
    const MatrixLayout layout = dense_like(output);
    Workspace scratch;
    // Not the caller's: split-K candidates need more than most picks do.
    Workspace workspace;
    return tuner.pick(key, [&](const kern::Cfg& cfg) {
        float* mu = scratch.reserve(2 * layout.size());
        launch(cfg, mu, mu + layout.size(), layout, workspace);
        check_cuda(cudaStreamSynchronize(stream), "tune::pick");
    });
}

}  // namespace

kern::Cfg pick_moment_gemm_fwd(Tuner& tuner, MomentsView a, MomentsView b,
                               const MatrixLayout& z, kern::GemmEpi epi,
                               Stream stream) {
    const OpKey key = key_for(Op::kMomentGemmFwd, a.layout.rows, b.layout);
    return pick(tuner, key, z, stream,
                [&](const kern::Cfg& cfg, float* mu, float* var,
                    const MatrixLayout& layout, Workspace& workspace) {
                    kern::cuda::moment_gemm_fwd(a, b, {mu, var, layout}, epi,
                                                cfg, workspace, stream);
                });
}

kern::Cfg pick_moment_gemm_bwd_in(Tuner& tuner, MomentsDeltaView dz,
                                  MomentsView b, const MatrixLayout& da,
                                  Stream stream) {
    const OpKey key = key_for(Op::kMomentGemmBwdIn, dz.layout.rows, b.layout);
    return pick(tuner, key, da, stream,
                [&](const kern::Cfg& cfg, float* dmu, float* dvar,
                    const MatrixLayout& layout, Workspace& workspace) {
                    kern::cuda::moment_gemm_bwd_in(dz, b, {dmu, dvar, layout},
                                                   cfg, workspace, stream);
                });
}

kern::Cfg pick_moment_gemm_bwd_par(Tuner& tuner, MomentsView a,
                                   MomentsDeltaView dz, MomentsView b,
                                   const MatrixLayout& db, Stream stream) {
    const OpKey key = key_for(Op::kMomentGemmBwdPar, a.layout.rows, b.layout);
    return pick(tuner, key, db, stream,
                [&](const kern::Cfg& cfg, float* dmu, float* dvar,
                    const MatrixLayout& layout, Workspace& workspace) {
                    kern::cuda::moment_gemm_bwd_par(
                        a, dz, b, {dmu, dvar, layout}, cfg, workspace, stream);
                });
}

}  // namespace stealth::tune
