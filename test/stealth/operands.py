"""Random inputs of Z = A B + bias and the tolerance checks of its outputs."""

from test.stealth.tolerance import (
    assert_mu_close,
    assert_step_close,
    assert_var_close,
    largest_product_per_row,
    mu_atol,
)

import numpy as np


class Operands:
    """Random float32 A (M, K), B as a weight (N, K), bias (N,), delta of Z."""

    def __init__(self, M, N, K):
        rng = np.random.default_rng(0)

        def normal(*shape):
            return rng.normal(size=shape).astype(np.float32)

        def variance(*shape):
            return rng.uniform(0.01, 0.5, size=shape).astype(np.float32)

        self.mu_a, self.var_a = normal(M, K), variance(M, K)
        self.mu_b, self.var_b = normal(N, K), variance(N, K)
        self.bias_mu, self.bias_var = normal(N), variance(N)
        self.dmu_z, self.dvar_z = normal(M, N), -variance(M, N)


def assert_fwd_close(x, z, ref_z):
    K = x.mu_a.shape[1]
    assert_mu_close(
        z[0], ref_z[0], K, largest_product_per_row(x.mu_a, x.mu_b.T)
    )
    assert_var_close(z[1], ref_z[1])


def assert_bwd_in_close(x, da, ref_da):
    N = x.dmu_z.shape[1]
    assert_mu_close(
        da[0], ref_da[0], N, largest_product_per_row(x.dmu_z, x.mu_b)
    )
    assert_var_close(da[1], ref_da[1])


def assert_bwd_par_close(x, db, ref_db):
    """Compares as (K, N): the tolerance is per row of mu_a^T dmu_z."""
    M = x.dmu_z.shape[0]
    abs_a_abs_dz_row = largest_product_per_row(x.mu_a.T, x.dmu_z)
    assert_mu_close(db[0].T, ref_db[0].T, M, x.var_b.T * abs_a_abs_dz_row)
    assert_var_close(db[1].T, ref_db[1].T)


def assert_bias_delta_close(x, db, ref_db):
    """One output per column of dz, a sum over its M rows."""
    M = x.dmu_z.shape[0]
    largest_dz = np.abs(x.dmu_z).max(axis=0)
    assert_mu_close(db[0], ref_db[0], M, x.bias_var * largest_dz)
    assert_var_close(db[1], ref_db[1])


def assert_params_after_step_close(x, before, new, ref):
    """before, ref: (mu, var) of the weight (N, K), then of the bias. new
    has no bias entry when the layer has no bias."""
    M = x.dmu_z.shape[0]
    abs_a_abs_dz_row = largest_product_per_row(x.mu_a.T, x.dmu_z)
    weight_atol = mu_atol(M, x.var_b.T * abs_a_abs_dz_row).T
    assert_step_close(before[0], new[0], ref[0], weight_atol)
    if len(new) > 1:
        bias_atol = mu_atol(M, x.bias_var * np.abs(x.dmu_z).max(axis=0))
        assert_step_close(before[1], new[1], ref[1], bias_atol)
