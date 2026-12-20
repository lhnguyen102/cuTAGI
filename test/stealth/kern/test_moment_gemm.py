import unittest
from test.stealth.devices import requires_cuda
from test.stealth.operands import (
    Operands,
    assert_bwd_in_close,
    assert_bwd_par_close,
    assert_fwd_close,
)
from test.stealth.ref64 import moment_gemm as ref64
from test.stealth.tolerance import assert_bit_equal

import numpy as np
from cutagi_stealth import _kern

CFGS = _kern.moment_gemm_cfgs()
DEFAULT_CFG = CFGS[0]
UNSPLIT_CFGS = [c for c in CFGS if c != "cublas" and "split" not in c]

SHAPES_MNK = [
    (1, 1, 1),
    (3, 5, 7),
    (127, 33, 65),
    (256, 512, 768),
    (1, 10, 784),
    # At and one above the CUDA tile of fwd in every dimension.
    (128, 64, 8),
    (129, 65, 9),
]


class MomentGemmTests:
    device: str

    def fwd(self, x, bias=(), device=None, cfg=None):
        return _kern.moment_gemm_fwd(
            x.mu_a,
            x.var_a,
            x.mu_b,
            x.var_b,
            *bias,
            device=device or self.device,
            cfg=cfg,
        )

    def bwd_in(self, x, device=None, cfg=None):
        return _kern.moment_gemm_bwd_in(
            x.dmu_z, x.dvar_z, x.mu_b, device=device or self.device, cfg=cfg
        )

    def bwd_par(self, x, device=None, cfg=None):
        return _kern.moment_gemm_bwd_par(
            x.mu_a,
            x.dmu_z,
            x.dvar_z,
            x.var_b,
            device=device or self.device,
            cfg=cfg,
        )

    def test_fwd_matches_ref64(self):
        for M, N, K in SHAPES_MNK:
            x = Operands(M, N, K)
            for bias in [(), (x.bias_mu, x.bias_var)]:
                with self.subTest(M=M, N=N, K=K, has_bias=bool(bias)):
                    ref_z = ref64.moment_gemm_fwd(
                        x.mu_a, x.var_a, x.mu_b.T, x.var_b.T, *bias
                    )
                    assert_fwd_close(x, self.fwd(x, bias), ref_z)

    def test_bwd_in_matches_ref64(self):
        for M, N, K in SHAPES_MNK:
            with self.subTest(M=M, N=N, K=K):
                x = Operands(M, N, K)
                ref_da = ref64.moment_gemm_bwd_in(x.dmu_z, x.dvar_z, x.mu_b.T)
                assert_bwd_in_close(x, self.bwd_in(x), ref_da)

    def test_bwd_par_matches_ref64(self):
        for M, N, K in SHAPES_MNK:
            with self.subTest(M=M, N=N, K=K):
                x = Operands(M, N, K)
                ref_dmu, ref_dvar = ref64.moment_gemm_bwd_par(
                    x.mu_a, x.dmu_z, x.dvar_z, x.var_b.T
                )
                assert_bwd_par_close(
                    x, self.bwd_par(x), (ref_dmu.T, ref_dvar.T)
                )

    def test_fwd_matches_monte_carlo(self):
        M, N, K = 4, 3, 5
        num_samples = 1_000_000
        x = Operands(M, N, K)
        mu_z, var_z = self.fwd(x)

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
        _, var_z = self.fwd(x)
        _, dvar_a = self.bwd_in(x)
        _, dvar_b = self.bwd_par(x)
        self.assertTrue((var_z >= 0).all())
        self.assertTrue((dvar_a <= 0).all())
        self.assertTrue((dvar_b <= 0).all())

    def test_zero_delta_gives_zero_delta(self):
        x = Operands(3, 5, 7)
        x.dmu_z = x.dvar_z = np.zeros_like(x.dmu_z)
        for delta in [*self.bwd_in(x), *self.bwd_par(x)]:
            np.testing.assert_array_equal(delta, 0.0)


class TestMomentGemmCpu(MomentGemmTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestMomentGemmCuda(MomentGemmTests, unittest.TestCase):
    device = "cuda"

    def test_matches_cpu(self):
        for M, N, K in SHAPES_MNK:
            with self.subTest(M=M, N=N, K=K):
                x = Operands(M, N, K)
                bias = (x.bias_mu, x.bias_var)
                assert_fwd_close(
                    x, self.fwd(x, bias), self.fwd(x, bias, device="cpu")
                )
                assert_bwd_in_close(
                    x, self.bwd_in(x), self.bwd_in(x, device="cpu")
                )
                assert_bwd_par_close(
                    x, self.bwd_par(x), self.bwd_par(x, device="cpu")
                )

    def test_every_cfg_matches_ref64(self):
        for M, N, K in SHAPES_MNK:
            x = Operands(M, N, K)
            bias = (x.bias_mu, x.bias_var)
            b_mu, b_var = x.mu_b.T, x.var_b.T
            ref_z = ref64.moment_gemm_fwd(x.mu_a, x.var_a, b_mu, b_var, *bias)
            ref_da = ref64.moment_gemm_bwd_in(x.dmu_z, x.dvar_z, b_mu)
            ref_dmu, ref_dvar = ref64.moment_gemm_bwd_par(
                x.mu_a, x.dmu_z, x.dvar_z, b_var
            )
            for cfg in CFGS:
                with self.subTest(M=M, N=N, K=K, cfg=cfg):
                    assert_fwd_close(x, self.fwd(x, bias, cfg=cfg), ref_z)
                    assert_bwd_in_close(x, self.bwd_in(x, cfg=cfg), ref_da)
                    assert_bwd_par_close(
                        x, self.bwd_par(x, cfg=cfg), (ref_dmu.T, ref_dvar.T)
                    )

    def test_two_runs_are_bit_equal(self):
        x = Operands(256, 512, 768)
        for cfg in CFGS:
            for op in [self.fwd, self.bwd_in, self.bwd_par]:
                with self.subTest(op=op.__name__, cfg=cfg):
                    for first, second in zip(op(x, cfg=cfg), op(x, cfg=cfg)):
                        assert_bit_equal(first, second)

    def test_unsplit_cfgs_are_bit_equal_to_the_default(self):
        """The tile decides who computes a sum, not the order of its terms."""
        x = Operands(129, 65, 100)
        for cfg in UNSPLIT_CFGS:
            for op in [self.fwd, self.bwd_in, self.bwd_par]:
                with self.subTest(op=op.__name__, cfg=cfg):
                    for out, default_out in zip(
                        op(x, cfg=cfg), op(x, cfg=DEFAULT_CFG)
                    ):
                        assert_bit_equal(out, default_out)
