"""Float64 reference for Z = A B with independent Gaussian A, B (design 5.2).

Shapes: A (M, K), B (K, N), Z (M, N).
"""

import numpy as np


def _f64(*arrays):
    return [np.asarray(x, dtype=np.float64) for x in arrays]


def moment_gemm_fwd(mu_a, var_a, mu_b, var_b, bias_mu=0.0, bias_var=0.0):
    mu_a, var_a, mu_b, var_b, bias_mu, bias_var = _f64(
        mu_a, var_a, mu_b, var_b, bias_mu, bias_var
    )
    mu_z = mu_a @ mu_b + bias_mu
    var_z = var_a @ (mu_b**2 + var_b) + mu_a**2 @ var_b + bias_var
    return mu_z, var_z


def moment_gemm_bwd_in(dmu_z, dvar_z, mu_b):
    dmu_z, dvar_z, mu_b = _f64(dmu_z, dvar_z, mu_b)
    return dmu_z @ mu_b.T, dvar_z @ (mu_b**2).T


def moment_gemm_bwd_par(mu_a, dmu_z, dvar_z, var_b):
    mu_a, dmu_z, dvar_z, var_b = _f64(mu_a, dmu_z, dvar_z, var_b)
    dmu_b = var_b * (mu_a.T @ dmu_z)
    dvar_b = var_b**2 * ((mu_a**2).T @ dvar_z)
    return dmu_b, dvar_b
