#include "stealth/kern/reduce.h"

#include "../row_act_math.h"
#include "stealth/moments_view.h"

namespace stealth::kern::cpu {
namespace {

// A float sum in index order drifts by 1.2e-4 relative over a 50267-wide row
// (Remax); a double keeps the row sum at float precision.
template <class Term>
float row_sum(int cols, const Term& term) {
    double sum = 0.0;
    for (int j = 0; j < cols; j++) {
        sum += term(j);
    }
    return static_cast<float>(sum);
}

// Writes element j of the row from at(j).
template <class At>
void write_row(int cols, const At& at, float* mu_out, float* var_out,
               float* rho) {
    for (int j = 0; j < cols; j++) {
        const RowActAt a = at(j);
        mu_out[j] = a.mu;
        var_out[j] = a.var;
        rho[j] = a.rho;
    }
}

void row_fwd(RowAct act, const float* mu, const float* var, int cols,
             float* mu_out, float* var_out, float* rho) {
    switch (act) {
        case RowAct::kSoftmax: {
            int first_max = 0;
            for (int j = 1; j < cols; j++) {
                if (mu[j] > mu[first_max]) first_max = j;
            }
            SoftmaxRow row{mu[first_max], var[first_max], 0.0f};
            row.sum_exp =
                row_sum(cols, [&](int j) { return expf(mu[j] - row.mu_max); });
            write_row(
                cols, [&](int j) { return softmax_at(mu[j], var[j], row); },
                mu_out, var_out, rho);
            return;
        }
        case RowAct::kRemax: {
            const LogNormalSum row = log_normal_sum(
                row_sum(
                    cols,
                    [&](int j) { return mixture_relu_at(mu[j], var[j]).mu; }),
                row_sum(cols, [&](int j) {
                    return mixture_relu_at(mu[j], var[j]).var;
                }));
            const float sum_mu_a = row_sum(cols, [&](int j) {
                return remax_unnormalized(mu[j], var[j], row).mu;
            });
            write_row(
                cols,
                [&](int j) { return remax_at(mu[j], var[j], row, sum_mu_a); },
                mu_out, var_out, rho);
            return;
        }
        case RowAct::kClosedFormSoftmax: {
            const LogNormalSum row = log_normal_sum(
                row_sum(cols,
                        [&](int j) { return exp_moments(mu[j], var[j]).mu; }),
                row_sum(cols,
                        [&](int j) { return exp_moments(mu[j], var[j]).var; }));
            write_row(
                cols,
                [&](int j) {
                    return closed_form_softmax_at(mu[j], var[j], row);
                },
                mu_out, var_out, rho);
            return;
        }
    }
}

}  // namespace

void row_act_fwd(RowAct act, const Moments& in, const Moments& out,
                 float* rho) {
    const MatrixLayout layout = row_major(in.shape);
    for (int r = 0; r < layout.rows; r++) {
        const size_t base = layout(r, 0);
        row_fwd(act, in.mu + base, in.var + base, layout.cols, out.mu + base,
                out.var + base, rho + base);
    }
}

void row_act_bwd(const MomentsDelta& dout, const float* mu_out,
                 const float* rho, const MomentsDelta& din) {
    const MatrixLayout layout = row_major(dout.shape);
    for (int r = 0; r < layout.rows; r++) {
        const size_t base = layout(r, 0);
        const float* dmu = dout.dmu + base;
        const float* dvar = dout.dvar + base;
        const float* mu = mu_out + base;
        const float sum_mu_dmu =
            row_sum(layout.cols, [&](int j) { return mu[j] * dmu[j]; });
        const float sum_mu2_dvar = row_sum(
            layout.cols, [&](int j) { return mu[j] * mu[j] * dvar[j]; });
        for (int j = 0; j < layout.cols; j++) {
            const RowDelta d =
                row_delta_at(dmu[j], dvar[j], mu[j], rho[base + j], sum_mu_dmu,
                             sum_mu2_dvar);
            din.dmu[base + j] = d.dmu;
            din.dvar[base + j] = d.dvar;
        }
    }
}

}  // namespace stealth::kern::cpu
