#pragma once

#include "stealth/kern/elementwise.h"
#include "stealth/kern/moment_gemm.h"
#include "stealth/kern/observation.h"
#include "stealth/kern/reduce.h"
#include "stealth/kern/update.h"

namespace stealth::kern {

enum class Provider { kCpu, kCuda };

// cfg, workspace and stream are for kCuda: kCpu has one method, needs no
// temporaries and returns when done.
inline void moment_gemm_fwd(Provider provider, MomentsView a, MomentsView b,
                            MomentsView z, GemmEpi epi, const Cfg& cfg,
                            Workspace& workspace, Stream stream) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_fwd(a, b, z, epi, cfg, workspace, stream)
        : cpu::moment_gemm_fwd(a, b, z, epi);
}

inline void moment_gemm_bwd_in(Provider provider, MomentsDeltaView dz,
                               MomentsView b, MomentsDeltaView da,
                               const Cfg& cfg, Workspace& workspace,
                               Stream stream) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_bwd_in(dz, b, da, cfg, workspace, stream)
        : cpu::moment_gemm_bwd_in(dz, b, da);
}

inline void moment_gemm_bwd_par(Provider provider, MomentsView a,
                                MomentsDeltaView dz, MomentsView b,
                                MomentsDeltaView db, const Cfg& cfg,
                                Workspace& workspace, Stream stream) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_bwd_par(a, dz, b, db, cfg, workspace, stream)
        : cpu::moment_gemm_bwd_par(a, dz, b, db);
}

inline void moment_gemm_bwd_bias(Provider provider, MomentsDeltaView dz,
                                 const float* bias_var,
                                 const MomentsDelta& dbias, Stream stream) {
    provider == Provider::kCuda
        ? cuda::moment_gemm_bwd_bias(dz, bias_var, dbias, stream)
        : cpu::moment_gemm_bwd_bias(dz, bias_var, dbias);
}

inline void update_param(Provider provider, const Moments& param,
                         const MomentsDelta& delta, float cap_factor,
                         float var_factor, Stream stream) {
    provider == Provider::kCuda
        ? cuda::update_param(param, delta, cap_factor, var_factor, stream)
        : cpu::update_param(param, delta, cap_factor, var_factor);
}

inline void act_fwd(Provider provider, Act act, const Moments& in,
                    const Moments& out, float* jcb, Stream stream) {
    provider == Provider::kCuda ? cuda::act_fwd(act, in, out, jcb, stream)
                                : cpu::act_fwd(act, in, out, jcb);
}

inline void act_bwd(Provider provider, const MomentsDelta& dout,
                    const float* jcb, const MomentsDelta& din, Stream stream) {
    provider == Provider::kCuda ? cuda::act_bwd(dout, jcb, din, stream)
                                : cpu::act_bwd(dout, jcb, din);
}

inline void add(Provider provider, const Moments& a, const Moments& b,
                const Moments& out, Stream stream) {
    provider == Provider::kCuda ? cuda::add(a, b, out, stream)
                                : cpu::add(a, b, out);
}

inline void mul_const(Provider provider, const Moments& in, float c,
                      const Moments& out, Stream stream) {
    provider == Provider::kCuda ? cuda::mul_const(in, c, out, stream)
                                : cpu::mul_const(in, c, out);
}

inline void zero(Provider provider, const Moments& out, Stream stream) {
    provider == Provider::kCuda ? cuda::zero(out, stream) : cpu::zero(out);
}

inline void copy(Provider provider, const Moments& src, const Moments& dst,
                 const CopyLayout& layout, Stream stream) {
    provider == Provider::kCuda ? cuda::copy(src, dst, layout, stream)
                                : cpu::copy(src, dst, layout);
}

inline void row_act_fwd(Provider provider, RowAct act, const Moments& in,
                        const Moments& out, float* rho, Stream stream) {
    provider == Provider::kCuda ? cuda::row_act_fwd(act, in, out, rho, stream)
                                : cpu::row_act_fwd(act, in, out, rho);
}

inline void row_act_bwd(Provider provider, const MomentsDelta& dout,
                        const float* mu_out, const float* rho,
                        const MomentsDelta& din, Stream stream) {
    provider == Provider::kCuda
        ? cuda::row_act_bwd(dout, mu_out, rho, din, stream)
        : cpu::row_act_bwd(dout, mu_out, rho, din);
}

inline void observe_gaussian(Provider provider, const Moments& out,
                             const float* y, const float* var_obs,
                             const MomentsDelta& dout, Stream stream) {
    provider == Provider::kCuda
        ? cuda::observe_gaussian(out, y, var_obs, dout, stream)
        : cpu::observe_gaussian(out, y, var_obs, dout);
}

inline void observe_from_grad(Provider provider, const Moments& out,
                              const float* grad, const float* fisher,
                              const MomentsDelta& dout, Stream stream) {
    provider == Provider::kCuda
        ? cuda::observe_from_grad(out, grad, fisher, dout, stream)
        : cpu::observe_from_grad(out, grad, fisher, dout);
}

inline void observe_heteroscedastic(Provider provider, const Moments& out,
                                    const float* y, const MomentsDelta& dout,
                                    Stream stream) {
    provider == Provider::kCuda
        ? cuda::observe_heteroscedastic(out, y, dout, stream)
        : cpu::observe_heteroscedastic(out, y, dout);
}

inline void observe_hrc(Provider provider, const Moments& out,
                        const HrcTree& tree, const float* labels,
                        const float* var_obs, const MomentsDelta& dout,
                        Stream stream) {
    provider == Provider::kCuda
        ? cuda::observe_hrc(out, tree, labels, var_obs, dout, stream)
        : cpu::observe_hrc(out, tree, labels, var_obs, dout);
}

}  // namespace stealth::kern
