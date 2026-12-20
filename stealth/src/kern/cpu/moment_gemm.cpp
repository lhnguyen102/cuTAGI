#include "stealth/kern/moment_gemm.h"

#include <algorithm>
#include <thread>
#include <vector>

namespace stealth::kern::cpu {
namespace {

// Calls fn(row, col) once per element of a rows x cols output, split across
// threads. Each element is computed by one thread, so results do not depend on
// the thread count.
template <typename Fn>
void parallel_for_each(int rows, int cols, const Fn& fn) {
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t num_threads = std::min<size_t>(
        std::max(1u, std::thread::hardware_concurrency()), total);

    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (size_t t = 0; t < num_threads; t++) {
        const size_t begin = total * t / num_threads;
        const size_t end = total * (t + 1) / num_threads;
        threads.emplace_back([=, &fn] {
            for (size_t i = begin; i < end; i++) {
                fn(static_cast<int>(i / cols), static_cast<int>(i % cols));
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
}

}  // namespace

void moment_gemm_fwd(MomentsView a, MomentsView b, MomentsView z, GemmEpi epi) {
    const int K = a.layout.cols;
    parallel_for_each(z.layout.rows, z.layout.cols, [&](int m, int n) {
        float sum_mu = 0.0f;
        float sum_var = 0.0f;
        for (int k = 0; k < K; k++) {
            const float mu_a = a.mu[a.layout(m, k)];
            const float var_a = a.var[a.layout(m, k)];
            const float mu_b = b.mu[b.layout(k, n)];
            const float var_b = b.var[b.layout(k, n)];
            sum_mu += mu_a * mu_b;
            sum_var += var_a * (mu_b * mu_b + var_b) + mu_a * mu_a * var_b;
        }
        if (epi.bias_mu != nullptr) {
            sum_mu += epi.bias_mu[n];
            sum_var += epi.bias_var[n];
        }
        z.mu[z.layout(m, n)] = sum_mu;
        z.var[z.layout(m, n)] = sum_var;
    });
}

void moment_gemm_bwd_in(MomentsDeltaView dz, MomentsView b,
                        MomentsDeltaView da) {
    const int N = dz.layout.cols;
    parallel_for_each(da.layout.rows, da.layout.cols, [&](int m, int k) {
        float sum_dmu = 0.0f;
        float sum_dvar = 0.0f;
        for (int n = 0; n < N; n++) {
            const float mu_b = b.mu[b.layout(k, n)];
            sum_dmu += dz.dmu[dz.layout(m, n)] * mu_b;
            sum_dvar += dz.dvar[dz.layout(m, n)] * mu_b * mu_b;
        }
        da.dmu[da.layout(m, k)] = sum_dmu;
        da.dvar[da.layout(m, k)] = sum_dvar;
    });
}

void moment_gemm_bwd_par(MomentsView a, MomentsDeltaView dz, MomentsView b,
                         MomentsDeltaView db) {
    const int M = a.layout.rows;
    parallel_for_each(db.layout.rows, db.layout.cols, [&](int k, int n) {
        float sum_dmu = 0.0f;
        float sum_dvar = 0.0f;
        for (int m = 0; m < M; m++) {
            const float mu_a = a.mu[a.layout(m, k)];
            sum_dmu += mu_a * dz.dmu[dz.layout(m, n)];
            sum_dvar += mu_a * mu_a * dz.dvar[dz.layout(m, n)];
        }
        const float var_b = b.var[b.layout(k, n)];
        db.dmu[db.layout(k, n)] = var_b * sum_dmu;
        db.dvar[db.layout(k, n)] = var_b * var_b * sum_dvar;
    });
}

void moment_gemm_bwd_bias(MomentsDeltaView dz, const float* bias_var,
                          const MomentsDelta& dbias) {
    parallel_for_each(1, dz.layout.cols, [&](int, int n) {
        float sum_dmu = 0.0f;
        float sum_dvar = 0.0f;
        for (int m = 0; m < dz.layout.rows; m++) {
            sum_dmu += dz.dmu[dz.layout(m, n)];
            sum_dvar += dz.dvar[dz.layout(m, n)];
        }
        dbias.dmu[n] = bias_var[n] * sum_dmu;
        dbias.dvar[n] = bias_var[n] * bias_var[n] * sum_dvar;
    });
}

}  // namespace stealth::kern::cpu
