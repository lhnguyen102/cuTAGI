import unittest
from test.stealth.devices import requires_cuda
from test.stealth.layers.act_cases import (
    PairCase,
    legacy_act_fwd,
    stealth_act_fwd,
)
from test.stealth.operands import assert_bwd_in_close
from test.stealth.ref64 import act as ref64_act
from test.stealth.tolerance import (
    ACT_ATOL,
    assert_act_close,
    closed_form_var_atol,
)

import numpy as np

import pytagi.nn as legacy_nn
from pytagi.stealth import EvenExp, MixtureReLU, MixtureSigmoid, MixtureTanh

ACTS = {
    "mixture_relu": (MixtureReLU, legacy_nn.MixtureReLU),
    "mixture_sigmoid": (MixtureSigmoid, legacy_nn.MixtureSigmoid),
    "mixture_tanh": (MixtureTanh, legacy_nn.MixtureTanh),
    "even_exp": (EvenExp, legacy_nn.EvenExp),
}
# Legacy CUDA MixtureSigmoid and MixtureTanh compute a wrong var
# (test/stealth/LEGACY_DIFFS.md); their mu and jcb are compared.
NO_LEGACY_VAR = {("mixture_sigmoid", "cuda"), ("mixture_tanh", "cuda")}
BATCH_SIZES = [1, 64]
MONTE_CARLO_SAMPLES = 1_000_000
MONTE_CARLO_SIGMAS = 3.0


def sample_moments(name, mu, var, std_normal):
    """Sample mean and var of f(z), z = mu + sqrt(var) t, and their standard
    errors, for each element of mu."""
    stats = np.empty((4,) + mu.shape)
    for i in np.ndindex(mu.shape):
        z = np.float64(mu[i]) + np.sqrt(np.float64(var[i])) * std_normal
        if name == "mixture_relu":
            out = np.maximum(z, 0.0)
        elif name == "mixture_sigmoid":
            out = 0.5 * np.clip(z, -1.0, 1.0) + 0.5
        elif name == "mixture_tanh":
            out = np.clip(z, -1.0, 1.0)
        elif name == "even_exp":
            odd = np.ravel_multi_index(i, mu.shape) % 2 == 1
            out = np.exp(z) if odd else z
        else:
            raise ValueError(f"unknown activation {name}")
        mean, variance = out.mean(), out.var()
        fourth = np.mean((out - mean) ** 4)
        n = std_normal.size
        stats[(slice(None),) + i] = (
            mean,
            variance,
            np.sqrt(variance / n),
            np.sqrt(max(fourth - variance**2, 0.0) / n),
        )
    return stats


def grid():
    """mu in [-4, 4] x var in [1e-4, 4], one row per var."""
    mu = np.linspace(-4.0, 4.0, 9)
    var = np.logspace(-4.0, np.log10(4.0), 5)
    mu, var = np.meshgrid(mu, var)
    return mu.astype(np.float32), var.astype(np.float32)


def legacy_var_atol(name, mu_in, var_in, legacy_mu_out):
    """Legacy takes var = E[a^2] - E[a]^2 from terms of size (|mu| + 1)^2 +
    var, and EvenExp's e^var - 1 from expf(var) - 1 times e^(2 mu + var):
    float32 rounds them to 1e-6 of that size (LEGACY_DIFFS.md)."""
    if name == "even_exp":
        size = np.asarray(legacy_mu_out, dtype=np.float64) ** 2
    else:
        size = (np.abs(mu_in.astype(np.float64)) + 1.0) ** 2 + var_in
    return ACT_ATOL * size


class ActMixtureTests:
    device: str

    def test_fwd_matches_ref64(self):
        mu, var = grid()
        for name, (act, _) in ACTS.items():
            with self.subTest(act=name):
                new = stealth_act_fwd(act, self.device, mu, var)
                assert_act_close(
                    new,
                    ref64_act.fwd(name, mu, var),
                    closed_form_var_atol(var),
                    mu_atol=ACT_ATOL,
                )

    def test_fwd_matches_legacy(self):
        mu, var = grid()
        for name, (act, legacy_act) in ACTS.items():
            with self.subTest(act=name):
                new = stealth_act_fwd(act, self.device, mu, var)
                legacy = legacy_act_fwd(legacy_act, self.device, mu, var)
                var_atol = legacy_var_atol(name, mu, var, legacy[0])
                if (name, self.device) in NO_LEGACY_VAR:
                    var_atol = np.inf
                assert_act_close(new, legacy, var_atol, mu_atol=ACT_ATOL)

    def test_input_delta_of_linear_act_linear_matches_legacy_and_ref64(self):
        for name, acts in ACTS.items():
            for batch_size in BATCH_SIZES:
                with self.subTest(act=name, batch_size=batch_size):
                    case = PairCase(name, *acts, self.device, batch_size)
                    delta = case.input_delta()
                    ref, gate = case.ref64_input_delta()
                    assert_bwd_in_close(gate, delta, ref)
                    assert_bwd_in_close(gate, delta, case.legacy_input_delta())

    def test_moments_match_monte_carlo(self):
        """Within MONTE_CARLO_SIGMAS standard errors of the sample stats, +
        the 1e-6 floor of the mixture acts + ACT_ATOL of float32 rounding:
        where every sample is the same, the standard error is 0."""
        mu, var = grid()
        std_normal = np.random.default_rng(0).standard_normal(
            MONTE_CARLO_SAMPLES
        )
        for name, (act, _) in ACTS.items():
            with self.subTest(act=name):
                new_mu, new_var, _ = stealth_act_fwd(act, self.device, mu, var)
                mean, variance, mean_se, var_se = sample_moments(
                    name, mu, var, std_normal
                )
                atol = ref64_act.MIXTURE_FLOOR + ACT_ATOL
                np.testing.assert_array_less(
                    np.abs(new_mu - mean), MONTE_CARLO_SIGMAS * mean_se + atol
                )
                np.testing.assert_array_less(
                    np.abs(new_var - variance),
                    MONTE_CARLO_SIGMAS * var_se + atol,
                )

    def test_var_in_0_gives_the_point_mass_limit(self):
        """var_in 0 and a denormal var_in: f(mu), the 1e-6 floor of the
        var, jcb = f'(mu)."""
        mu = np.tile(np.float32([-2.0, -0.5, 0.5, 2.0]), (2, 1))
        var = np.float32([[0.0], [1e-40]]) * np.ones_like(mu)
        floor = np.full_like(mu, ref64_act.MIXTURE_FLOOR)
        expected = {
            "mixture_relu": ([1e-6, 1e-6, 0.5, 2.0], [0.0, 0.0, 1.0, 1.0]),
            "mixture_sigmoid": ([0.0, 0.25, 0.75, 1.0], [0.0, 0.5, 0.5, 0.0]),
            "mixture_tanh": ([-1.0, -0.5, 0.5, 1.0], [0.0, 1.0, 1.0, 0.0]),
        }
        for name, (mu_out, jcb) in expected.items():
            with self.subTest(act=name):
                new = stealth_act_fwd(ACTS[name][0], self.device, mu, var)
                ref = [np.broadcast_to(mu_out, mu.shape), floor]
                ref.append(np.broadcast_to(jcb, mu.shape))
                assert_act_close(new, ref, 0.0, mu_atol=ACT_ATOL)

    def test_var_is_not_negative(self):
        mu, var = grid()
        for name, (act, _) in ACTS.items():
            with self.subTest(act=name):
                _, new_var, _ = stealth_act_fwd(act, self.device, mu, var)
                self.assertTrue((new_var >= 0.0).all())


class TestActMixtureCpu(ActMixtureTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestActMixtureCuda(ActMixtureTests, unittest.TestCase):
    device = "cuda"
