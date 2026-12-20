import unittest
from test.stealth.devices import requires_cuda
from test.stealth.layers.act_cases import (
    HIDDEN_SIZE,
    PairCase,
    legacy_act_fwd,
    random_moments,
    stealth_act_fwd,
)
from test.stealth.operands import assert_bwd_in_close
from test.stealth.ref64 import act as ref64_act
from test.stealth.tolerance import assert_act_close, linearized_var_atol

import cutagi
import numpy as np

import pytagi.nn as legacy_nn
from pytagi.stealth import LeakyReLU, ReLU, Sigmoid, Softplus, Tanh


class LegacySoftplus:
    """pytagi.nn.Softplus fails: legacy binds Softplus as MixtureSoftplus."""

    def __init__(self):
        self._cpp_backend = cutagi.MixtureSoftplus()


ACTS = {
    "relu": (ReLU, legacy_nn.ReLU),
    "leaky_relu": (LeakyReLU, legacy_nn.LeakyReLU),
    "sigmoid": (Sigmoid, legacy_nn.Sigmoid),
    "tanh": (Tanh, legacy_nn.Tanh),
    "softplus": (Softplus, LegacySoftplus),
}
# Legacy CPU LeakyReLU writes no output (test/stealth/LEGACY_DIFFS.md).
NO_LEGACY_ORACLE = {("leaky_relu", "cpu")}
BATCH_SIZES = [1, 64]


class ActElementwiseTests:
    device: str

    def test_fwd_matches_legacy_and_ref64(self):
        rng = np.random.default_rng(0)
        for name in ACTS:
            for batch_size in BATCH_SIZES:
                mu, var = random_moments(rng, (batch_size, HIDDEN_SIZE))
                with self.subTest(act=name, batch_size=batch_size):
                    new = stealth_act_fwd(ACTS[name][0], self.device, mu, var)
                    ref = ref64_act.fwd(name, mu, var)
                    assert_act_close(new, ref, linearized_var_atol(ref[2], var))
                    if (name, self.device) not in NO_LEGACY_ORACLE:
                        legacy = legacy_act_fwd(
                            ACTS[name][1], self.device, mu, var
                        )
                        assert_act_close(
                            new, legacy, linearized_var_atol(legacy[2], var)
                        )

    def test_softplus_below_minus_5_matches_ref64(self):
        """Legacy log(1 + e^x) is 17% off at x = -15 (LEGACY_DIFFS.md)."""
        mu = np.linspace(-15.0, -5.0, 30, dtype=np.float32)[None]
        var = np.full_like(mu, 0.1)
        new = stealth_act_fwd(Softplus, self.device, mu, var)
        ref = ref64_act.fwd("softplus", mu, var)
        assert_act_close(new, ref, linearized_var_atol(ref[2], var))

    def test_input_delta_of_linear_act_linear_matches_legacy_and_ref64(self):
        for name in ACTS:
            for batch_size in BATCH_SIZES:
                with self.subTest(act=name, batch_size=batch_size):
                    case = PairCase(name, *ACTS[name], self.device, batch_size)
                    delta = case.input_delta()
                    ref, gate = case.ref64_input_delta()
                    assert_bwd_in_close(gate, delta, ref)
                    if (name, self.device) not in NO_LEGACY_ORACLE:
                        legacy = case.legacy_input_delta()
                        assert_bwd_in_close(gate, delta, legacy)


class TestActElementwiseCpu(ActElementwiseTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestActElementwiseCuda(ActElementwiseTests, unittest.TestCase):
    device = "cuda"
