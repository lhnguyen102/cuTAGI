"""V3 (design sec 9): one train step of a 3-Linear net vs legacy and ref64."""

import unittest
from test.stealth.devices import requires_cuda
from test.stealth.legacy_map import copy_linear_params, legacy_linear_params
from test.stealth.operands import Operands, assert_params_after_step_close
from test.stealth.ref64 import linear as ref64
from test.stealth.ref64 import update as ref64_update
from test.stealth.tolerance import V3_RTOL
from types import SimpleNamespace

import numpy as np

import pytagi
import pytagi.nn as legacy_nn
from pytagi.stealth import Linear, Sequential

LAYER_SIZES = [(20, 16), (16, 8), (8, 4)]
BATCH_SIZE = 32


def batch():
    """Input moments (mu_a, var_a) and output delta (dmu_z, dvar_z).

    At this scale the default cap (2 at batch 32) clips about 33% of the
    mean deltas, so the test covers clipped and unclipped parameters.
    """
    return Operands(BATCH_SIZE, LAYER_SIZES[-1][1], LAYER_SIZES[0][0])


def ref64_step(params, x):
    """params: (mu_w, var_w, mu_b, var_b) per layer.

    Returns per layer the [weight, bias] (mu, var) after one step and the
    operands of its D2 gate: the layer input mu_a, its output delta dmu_z,
    and its weight and bias variances as Operands names them.
    """
    mu_a, var_a = x.mu_a, x.var_a
    layer_inputs = []
    for layer_params in params:
        layer_inputs.append(mu_a)
        mu_a, var_a = ref64.fwd(mu_a, var_a, *layer_params)

    cap_factor = ref64_update.default_cap_factor(BATCH_SIZE)
    dmu_z, dvar_z = x.dmu_z, x.dvar_z
    after, gate_operands = [], []
    for (mu_w, var_w, mu_b, var_b), layer_input in reversed(
        list(zip(params, layer_inputs))
    ):
        weight_delta = ref64.weight_delta(layer_input, dmu_z, dvar_z, var_w)
        bias_delta = ref64.bias_delta(dmu_z, dvar_z, var_b)
        after.append(
            [
                ref64_update.step(mu_w, var_w, *weight_delta, cap_factor),
                ref64_update.step(mu_b, var_b, *bias_delta, cap_factor),
            ]
        )
        gate_operands.append(
            SimpleNamespace(
                mu_a=layer_input, dmu_z=dmu_z, var_b=var_w, bias_var=var_b
            )
        )
        dmu_z, dvar_z = ref64.input_delta(dmu_z, dvar_z, mu_w)
    return after[::-1], gate_operands[::-1]


class V3LinearTests:
    device: str

    def setUp(self):
        """Both nets start from the legacy init of seed 0. Neither calls
        set_cap_factor, so both clip with the default cap factor."""
        pytagi.manual_seed(0)
        self.legacy_net = legacy_nn.Sequential(
            *[legacy_nn.Linear(i, o) for i, o in LAYER_SIZES]
        )
        self.legacy_net.to_device(self.device)
        self.legacy_net.preinit_layer()

        self.layers = [Linear(i, o) for i, o in LAYER_SIZES]
        for legacy_layer, layer in zip(self.legacy_net.layers, self.layers):
            copy_linear_params(legacy_layer, layer)
        self.net = Sequential(*self.layers)
        self.net.to_device(self.device)

    def params(self):
        """[weight, bias] (mu, var) per layer."""
        return [
            [(p.mu, p.var) for p in [layer.weight, layer.bias]]
            for layer in self.layers
        ]

    def train_step(self, x):
        z = self.net(x.mu_a, x.var_a)
        self.net.set_delta_z(x.dmu_z, x.dvar_z)
        self.net.backward()
        self.net.step()
        return z

    def legacy_params_after_step(self, x):
        net = self.legacy_net
        net(x.mu_a, x.var_a)
        net.set_delta_z(x.dmu_z.ravel(), x.dvar_z.ravel())
        net.backward()
        net.step()
        net.params_to_host()
        return [
            legacy_linear_params(layer, (out_size, in_size))
            for (in_size, out_size), layer in zip(LAYER_SIZES, net.layers)
        ]

    def test_params_after_one_step_match_legacy_and_ref64(self):
        x = batch()
        before = self.params()
        ref, gate_operands = ref64_step(
            [(*weight, *bias) for weight, bias in before], x
        )
        self.train_step(x)
        new = self.params()
        legacy = self.legacy_params_after_step(x)

        for i in range(len(LAYER_SIZES)):
            with self.subTest(layer=i, oracle="ref64"):
                assert_params_after_step_close(
                    gate_operands[i], before[i], new[i], ref[i]
                )
            for name, j in [("weight", 0), ("bias", 1)]:
                for moment, k in [("mu", 0), ("var", 1)]:
                    with self.subTest(layer=i, param=name, moment=moment):
                        np.testing.assert_allclose(
                            new[i][j][k], legacy[i][j][k], rtol=V3_RTOL, atol=0
                        )

    def test_ten_steps_keep_moments_finite_and_variances_positive(self):
        """Output moments of each forward and params after each step."""
        x = batch()
        for step in range(10):
            z = self.train_step(x)
            moments = [(z.mu, z.var)] + [
                param for layer in self.params() for param in layer
            ]
            for k, (mu, var) in enumerate(moments):
                with self.subTest(step=step, moments=k):
                    self.assertTrue(np.isfinite(mu).all())
                    self.assertTrue(np.isfinite(var).all())
                    self.assertTrue((var > 0).all())


class TestV3LinearCpu(V3LinearTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestV3LinearCuda(V3LinearTests, unittest.TestCase):
    device = "cuda"
