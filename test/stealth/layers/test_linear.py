import itertools
import unittest
from test.stealth.devices import requires_cuda
from test.stealth.legacy_map import copy_linear_params
from test.stealth.operands import (
    Operands,
    assert_bias_delta_close,
    assert_bwd_in_close,
    assert_bwd_par_close,
    assert_fwd_close,
    assert_params_after_step_close,
)
from test.stealth.ref64 import linear as ref64
from test.stealth.ref64 import update as ref64_update
from test.stealth.tolerance import assert_bit_equal

import numpy as np

import pytagi
import pytagi.nn as legacy_nn
from pytagi.stealth import Linear, Sequential

SHAPES_IN_OUT = [
    (784, 100),
    (100, 10),
    (7, 3),
    # One above a CUDA tile in both dimensions.
    (129, 65),
]
CASES = [
    dict(
        in_size=in_size,
        out_size=out_size,
        batch_size=batch_size,
        has_bias=has_bias,
    )
    for (in_size, out_size), batch_size, has_bias in itertools.product(
        SHAPES_IN_OUT, [1, 64], [True, False]
    )
]
# None: the cap factor that legacy picks from the batch size.
CAP_FACTORS = [None, 20.0]
# The batch from which the default cap factor is 3, not 2.
STEP_CASES = CASES + [
    dict(in_size=7, out_size=3, batch_size=300, has_bias=True)
]


class Case:
    """One Linear layer in both libraries with the same parameters.

    identity_readout: the layer is followed by Linear(out, out) with weight I,
    variance 0 and no bias, which passes means, variances and deltas through
    unchanged. The tested Linear then is not the readout.
    """

    def __init__(
        self,
        in_size,
        out_size,
        batch_size,
        has_bias,
        device,
        identity_readout=False,
    ):
        self.x = Operands(batch_size, out_size, in_size)
        self.ref_bias = (
            (self.x.bias_mu, self.x.bias_var) if has_bias else (0.0, 0.0)
        )
        readout_args = (out_size, out_size)

        legacy_layers = [legacy_nn.Linear(in_size, out_size, bias=has_bias)]
        if identity_readout:
            legacy_layers.append(legacy_nn.Linear(*readout_args, bias=False))
        self.legacy_net = legacy_nn.Sequential(*legacy_layers)
        self.legacy_net.to_device(device)
        self.legacy_net.preinit_layer()
        if identity_readout:
            readout = self.legacy_net.layers[1]
            readout.mu_w = np.eye(out_size, dtype=np.float32).ravel()
            readout.var_w = np.zeros(out_size * out_size, np.float32)
        self.set_legacy_params(
            self.x.mu_b, self.x.var_b, self.x.bias_mu, self.x.bias_var
        )

        self.linear = Linear(in_size, out_size, bias=has_bias)
        copy_linear_params(self.legacy_linear, self.linear)
        layers = [self.linear]
        if identity_readout:
            layers.append(Linear(*readout_args, bias=False))
            copy_linear_params(self.legacy_net.layers[1], layers[1])
        self.net = Sequential(*layers)
        self.net.to_device(device)

    @property
    def legacy_linear(self):
        return self.legacy_net.layers[0]

    def set_legacy_params(self, mu_w, var_w, mu_b, var_b):
        layer = self.legacy_linear
        layer.mu_w, layer.var_w = mu_w.ravel(), var_w.ravel()
        if layer.bias:
            layer.mu_b, layer.var_b = mu_b, var_b
        self.legacy_net.params_to_device()

    def fwd(self):
        z = self.net(self.x.mu_a, self.x.var_a)
        return z.mu, z.var

    def legacy_fwd(self):
        z = self.legacy_net(self.x.mu_a, self.x.var_a)
        return [moment.reshape(self.x.dmu_z.shape) for moment in z]

    def ref64_fwd(self):
        x = self.x
        return ref64.fwd(x.mu_a, x.var_a, x.mu_b, x.var_b, *self.ref_bias)

    def backward(self):
        self.fwd()
        self.net.input_state_update = True
        self.net.set_delta_z(self.x.dmu_z, self.x.dvar_z)
        self.net.backward()

    def input_delta(self):
        delta = self.net.input_delta()
        return delta.dmu, delta.dvar

    def legacy_backward(self, dvar_z):
        self.legacy_fwd()
        self.legacy_net.input_state_update = True
        self.legacy_net.set_delta_z(self.x.dmu_z.ravel(), dvar_z.ravel())
        self.legacy_net.backward()

    def legacy_input_delta(self):
        self.legacy_backward(self.x.dvar_z)
        delta = self.legacy_net.get_input_states()
        return [moment.reshape(self.x.mu_a.shape) for moment in delta]

    def ref64_input_delta(self):
        return ref64.input_delta(self.x.dmu_z, self.x.dvar_z, self.x.mu_b)

    def weight_delta(self):
        delta = self.linear.weight_delta
        return delta.dmu, delta.dvar

    def bias_delta(self):
        delta = self.linear.bias_delta
        return delta.dmu, delta.dvar

    def legacy_param_deltas(self):
        """(dmu, dvar) of the weight, then of the bias.

        Legacy does not give the deltas of a CUDA layer to Python. Here one step
        adds them to parameters that are zero or 1e-30. The step resets variances <= 0, so it
        gets the negated dvar, in which the variance deltas are linear.
        """
        # Deltas are clipped to sqrt(var) / cap_factor: 1e15 with these values.
        almost_zero = 1e-30
        self.legacy_net.set_cap_factor(1e-30)
        self.legacy_backward(-self.x.dvar_z)
        x = self.x
        self.set_legacy_params(
            np.zeros_like(x.mu_b),
            np.full_like(x.var_b, almost_zero),
            np.zeros_like(x.bias_mu),
            np.full_like(x.bias_var, almost_zero),
        )
        self.legacy_net.step()
        self.legacy_net.params_to_host()
        layer = self.legacy_linear
        weight_delta = [
            np.reshape(layer.mu_w, x.mu_b.shape),
            -np.reshape(layer.var_w, x.var_b.shape),
        ]
        return weight_delta, [np.array(layer.mu_b), -np.array(layer.var_b)]

    def ref64_weight_delta(self):
        x = self.x
        return ref64.weight_delta(x.mu_a, x.dmu_z, x.dvar_z, x.var_b)

    def ref64_bias_delta(self):
        return ref64.bias_delta(self.x.dmu_z, self.x.dvar_z, self.x.bias_var)

    def params_before_step(self):
        x = self.x
        return [(x.mu_b, x.var_b), (x.bias_mu, x.bias_var)]

    def step(self, cap_factor, var_decay_tau):
        """(mu, var) of the weight, then of the bias, after one step."""
        self.backward()
        if cap_factor is not None:
            self.net.set_cap_factor(cap_factor)
        self.net.set_var_decay(var_decay_tau)
        self.net.step()
        params = [self.linear.weight, self.linear.bias]
        return [(p.mu, p.var) for p in params if p is not None]

    def legacy_step(self, cap_factor, var_decay_tau):
        if cap_factor is not None:
            self.legacy_net.set_cap_factor(cap_factor)
        self.legacy_net.set_var_decay(var_decay_tau)
        self.legacy_backward(self.x.dvar_z)
        self.legacy_net.step()
        self.legacy_net.params_to_host()
        layer = self.legacy_linear
        shape = self.x.mu_b.shape
        weight = (np.reshape(layer.mu_w, shape), np.reshape(layer.var_w, shape))
        return [weight, (np.array(layer.mu_b), np.array(layer.var_b))]

    def ref64_step(self, cap_factor, var_factor):
        """var_factor: the variance decay of the weight; the bias has none."""
        if cap_factor is None:
            cap_factor = ref64_update.default_cap_factor(len(self.x.mu_a))
        (mu_w, var_w), (mu_b, var_b) = self.params_before_step()
        weight = ref64_update.step(
            mu_w, var_w, *self.ref64_weight_delta(), cap_factor, var_factor
        )
        bias = ref64_update.step(
            mu_b, var_b, *self.ref64_bias_delta(), cap_factor
        )
        return [weight, bias]


class LinearTests:
    device: str

    def test_fwd_matches_legacy_and_ref64(self):
        for args in CASES:
            with self.subTest(**args):
                case = Case(**args, device=self.device)
                z = case.fwd()
                assert_fwd_close(case.x, z, case.ref64_fwd())
                assert_fwd_close(case.x, z, case.legacy_fwd())

    def test_input_delta_matches_legacy_and_ref64(self):
        for args in CASES:
            with self.subTest(**args):
                case = Case(**args, device=self.device)
                case.backward()
                delta = case.input_delta()
                assert_bwd_in_close(case.x, delta, case.ref64_input_delta())
                assert_bwd_in_close(case.x, delta, case.legacy_input_delta())

    def test_param_delta_matches_legacy_and_ref64(self):
        for args in CASES:
            with self.subTest(**args):
                case = Case(**args, device=self.device)
                case.backward()
                legacy_weight, legacy_bias = case.legacy_param_deltas()
                delta = case.weight_delta()
                assert_bwd_par_close(case.x, delta, case.ref64_weight_delta())
                assert_bwd_par_close(case.x, delta, legacy_weight)
                if args["has_bias"]:
                    delta = case.bias_delta()
                    assert_bias_delta_close(
                        case.x, delta, case.ref64_bias_delta()
                    )
                    assert_bias_delta_close(case.x, delta, legacy_bias)

    def assert_step_matches_legacy_and_ref64(self, args, step, var_factor):
        case = Case(**args, device=self.device)
        new = case.step(**step)
        before = case.params_before_step()
        x = case.x
        assert_params_after_step_close(
            x, before, new, case.ref64_step(step["cap_factor"], var_factor)
        )
        legacy = Case(**args, device=self.device)
        assert_params_after_step_close(
            x, before, new, legacy.legacy_step(**step)
        )

    def test_params_after_step_match_legacy_and_ref64(self):
        """The layer is the readout: the variance decay leaves it alone."""
        for args, cap_factor, tau in itertools.product(
            STEP_CASES, CAP_FACTORS, [0.0, 1000.0]
        ):
            step = dict(cap_factor=cap_factor, var_decay_tau=tau)
            with self.subTest(**args, **step):
                self.assert_step_matches_legacy_and_ref64(args, step, 1.0)

    def test_var_decay_of_a_hidden_layer_matches_legacy_and_ref64(self):
        tau = 1000.0
        for args, cap_factor in itertools.product(STEP_CASES, CAP_FACTORS):
            args = dict(args, identity_readout=True)
            step = dict(cap_factor=cap_factor, var_decay_tau=tau)
            with self.subTest(**args, **step):
                self.assert_step_matches_legacy_and_ref64(
                    args, step, ref64_update.var_decay_factor(tau, 0)
                )


class TestLinearCpu(LinearTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestLinearCuda(LinearTests, unittest.TestCase):
    device = "cuda"

    def test_matches_cpu(self):
        for args in CASES:
            with self.subTest(**args):
                cuda = Case(**args, device="cuda")
                cpu = Case(**args, device="cpu")
                assert_fwd_close(cuda.x, cuda.fwd(), cpu.fwd())
                cuda.backward()
                cpu.backward()
                assert_bwd_in_close(
                    cuda.x, cuda.input_delta(), cpu.input_delta()
                )
                assert_bwd_par_close(
                    cuda.x, cuda.weight_delta(), cpu.weight_delta()
                )
                if args["has_bias"]:
                    assert_bias_delta_close(
                        cuda.x, cuda.bias_delta(), cpu.bias_delta()
                    )


class TestLinearInit(unittest.TestCase):

    def test_same_seed_gives_the_legacy_parameters(self):
        for init_method in ["He", "Xavier"]:
            with self.subTest(init_method=init_method):
                args = dict(
                    input_size=30,
                    output_size=20,
                    gain_weight=0.5,
                    gain_bias=2.0,
                    init_method=init_method,
                )
                pytagi.manual_seed(7)
                legacy = legacy_nn.Linear(**args)
                pytagi.stealth.manual_seed(7)
                linear = Linear(**args)
                expected = Linear(**args)
                copy_linear_params(legacy, expected)
                assert_bit_equal(linear.weight.mu, expected.weight.mu)
                assert_bit_equal(linear.weight.var, expected.weight.var)
                assert_bit_equal(linear.bias.mu, expected.bias.mu)
                assert_bit_equal(linear.bias.var, expected.bias.var)

    def test_unknown_init_method_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "He or Xavier"):
            Linear(3, 2, init_method="Normal")
