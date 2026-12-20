"""Float64 reference for Linear: z = x W^T + b (design 5.2, 5.5).

Shapes: x (M, in), W (out, in), b (out,), z (M, out).
"""

from test.stealth.ref64 import moment_gemm

import numpy as np


def fwd(mu_x, var_x, mu_w, var_w, mu_b=0.0, var_b=0.0):
    return moment_gemm.moment_gemm_fwd(
        mu_x, var_x, mu_w.T, var_w.T, mu_b, var_b
    )


def input_delta(dmu_z, dvar_z, mu_w):
    return moment_gemm.moment_gemm_bwd_in(dmu_z, dvar_z, mu_w.T)


def weight_delta(mu_x, dmu_z, dvar_z, var_w):
    dmu, dvar = moment_gemm.moment_gemm_bwd_par(mu_x, dmu_z, dvar_z, var_w.T)
    return dmu.T, dvar.T


def bias_delta(dmu_z, dvar_z, var_b):
    """The bias is a weight whose input is 1 with zero variance."""
    var_b = var_b.astype(np.float64)
    dmu = var_b * dmu_z.sum(axis=0, dtype=np.float64)
    dvar = var_b**2 * dvar_z.sum(axis=0, dtype=np.float64)
    return dmu, dvar
