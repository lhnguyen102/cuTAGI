import unittest
from test.stealth.ref64 import moment_gemm as ref64
from test.stealth.tolerance import (
    assert_mu_close,
    assert_var_close,
    largest_product_per_row,
)

import numpy as np
from cutagi_stealth import _kern

SHAPES_MNK = [
    (1, 1, 1),
    (3, 5, 7),
    (127, 33, 65),
    (256, 512, 768),
    (1, 10, 784),
]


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


class TestMomentGemm(unittest.TestCase):
    def test_fwd_matches_ref64(self):
        for M, N, K in SHAPES_MNK:
            x = Operands(M, N, K)
            for bias in [(), (x.bias_mu, x.bias_var)]:
                with self.subTest(M=M, N=N, K=K, has_bias=bool(bias)):
                    mu_z, var_z = _kern.moment_gemm_fwd(
                        x.mu_a, x.var_a, x.mu_b, x.var_b, *bias
                    )
                    ref_mu, ref_var = ref64.moment_gemm_fwd(
                        x.mu_a, x.var_a, x.mu_b.T, x.var_b.T, *bias
                    )
                    abs_a_abs_b_row = largest_product_per_row(x.mu_a, x.mu_b.T)
                    assert_mu_close(mu_z, ref_mu, K, abs_a_abs_b_row)
                    assert_var_close(var_z, ref_var)

    def test_bwd_in_matches_ref64(self):
        for M, N, K in SHAPES_MNK:
            with self.subTest(M=M, N=N, K=K):
                x = Operands(M, N, K)
                dmu_a, dvar_a = _kern.moment_gemm_bwd_in(
                    x.dmu_z, x.dvar_z, x.mu_b
                )
                ref_dmu, ref_dvar = ref64.moment_gemm_bwd_in(
                    x.dmu_z, x.dvar_z, x.mu_b.T
                )
                abs_a_abs_b_row = largest_product_per_row(x.dmu_z, x.mu_b)
                assert_mu_close(dmu_a, ref_dmu, N, abs_a_abs_b_row)
                assert_var_close(dvar_a, ref_dvar)

    def test_bwd_par_matches_ref64(self):
        for M, N, K in SHAPES_MNK:
            with self.subTest(M=M, N=N, K=K):
                x = Operands(M, N, K)
                dmu_b, dvar_b = _kern.moment_gemm_bwd_par(
                    x.mu_a, x.dmu_z, x.dvar_z, x.var_b
                )
                ref_dmu, ref_dvar = ref64.moment_gemm_bwd_par(
                    x.mu_a, x.dmu_z, x.dvar_z, x.var_b.T
                )
                abs_a_abs_b_row = largest_product_per_row(x.mu_a.T, x.dmu_z)
                assert_mu_close(
                    dmu_b.T, ref_dmu, M, x.var_b.T * abs_a_abs_b_row
                )
                assert_var_close(dvar_b.T, ref_dvar)

    def test_fwd_matches_monte_carlo(self):
        M, N, K = 4, 3, 5
        num_samples = 1_000_000
        x = Operands(M, N, K)
        mu_z, var_z = _kern.moment_gemm_fwd(x.mu_a, x.var_a, x.mu_b, x.var_b)

        rng = np.random.default_rng(1)
        a = rng.normal(x.mu_a, np.sqrt(x.var_a), size=(num_samples, M, K))
        b = rng.normal(x.mu_b, np.sqrt(x.var_b), size=(num_samples, N, K))
        z = a @ b.transpose(0, 2, 1)

        sample_mu = z.mean(axis=0)
        squared_deviation = (z - sample_mu) ** 2
        sample_var = squared_deviation.mean(axis=0)
        mu_std_error = np.sqrt(sample_var / num_samples)
        var_std_error = squared_deviation.std(axis=0) / np.sqrt(num_samples)
        np.testing.assert_array_less(np.abs(mu_z - sample_mu), 3 * mu_std_error)
        np.testing.assert_array_less(
            np.abs(var_z - sample_var), 3 * var_std_error
        )

    def test_variance_signs(self):
        x = Operands(127, 33, 65)
        _, var_z = _kern.moment_gemm_fwd(x.mu_a, x.var_a, x.mu_b, x.var_b)
        _, dvar_a = _kern.moment_gemm_bwd_in(x.dmu_z, x.dvar_z, x.mu_b)
        _, dvar_b = _kern.moment_gemm_bwd_par(
            x.mu_a, x.dmu_z, x.dvar_z, x.var_b
        )
        self.assertTrue((var_z >= 0).all())
        self.assertTrue((dvar_a <= 0).all())
        self.assertTrue((dvar_b <= 0).all())

    def test_zero_delta_gives_zero_delta(self):
        x = Operands(3, 5, 7)
        zero = np.zeros_like(x.dmu_z)
        deltas = [
            *_kern.moment_gemm_bwd_in(zero, zero, x.mu_b),
            *_kern.moment_gemm_bwd_par(x.mu_a, zero, zero, x.var_b),
        ]
        for delta in deltas:
            np.testing.assert_array_equal(delta, 0.0)
