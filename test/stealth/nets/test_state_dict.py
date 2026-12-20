import unittest
from test.stealth.devices import requires_cuda
from test.stealth.legacy_map import copy_linear_params, state_dict_from_legacy
from test.stealth.tolerance import assert_bit_equal

import numpy as np
import torch

import pytagi
import pytagi.nn as legacy_nn
from pytagi.stealth import Linear, Sequential


def assert_state_dicts_bit_equal(test, a, b):
    test.assertEqual(list(a), list(b))
    for key in a:
        with test.subTest(key=key):
            assert_bit_equal(a[key], b[key])


class StateDictTests:
    device: str

    def net(self, *layers):
        net = Sequential(*layers)
        net.to_device(self.device)
        return net

    def two_layer_net(self):
        return self.net(Linear(5, 4), Linear(4, 3, bias=False))

    def test_torch_state_dict_round_trip(self):
        """A torch state_dict, mu = the torch parameter and var = 0, comes back
        with the same keys and bytes (design sec 9, T2)."""
        torch.manual_seed(0)
        module = torch.nn.Sequential(
            torch.nn.Linear(5, 4), torch.nn.Linear(4, 3, bias=False)
        )
        state_dict = {}
        for key, value in module.state_dict().items():
            state_dict[f"{key}.mu"] = value.numpy()
            state_dict[f"{key}.var"] = np.zeros_like(value.numpy())

        net = self.two_layer_net()
        net.load_state_dict(state_dict)
        assert_state_dicts_bit_equal(self, net.state_dict(), state_dict)

    def test_legacy_state_dict_gives_the_legacy_parameters(self):
        """A legacy state_dict gives the parameters that copy_linear_params
        copies from the layers (design sec 9, T3)."""
        pytagi.manual_seed(3)
        legacy_net = legacy_nn.Sequential(
            legacy_nn.Linear(5, 4), legacy_nn.Linear(4, 3, bias=False)
        )
        legacy_net.preinit_layer()

        net = self.two_layer_net()
        net.load_state_dict(
            state_dict_from_legacy(legacy_net.state_dict(), net)
        )
        expected = self.two_layer_net()
        for legacy_layer, layer in zip(legacy_net.layers, expected.layers):
            copy_linear_params(legacy_layer, layer)
        assert_state_dicts_bit_equal(
            self, net.state_dict(), expected.state_dict()
        )

    def test_params_after_step_round_trip(self):
        net = self.two_layer_net()
        x, dz = np.ones((2, 5), np.float32), np.ones((2, 3), np.float32)
        net(x)
        net.set_delta_z(dz, -dz)
        net.backward()
        net.step()

        copy = self.two_layer_net()
        copy.load_state_dict(net.state_dict())
        assert_state_dicts_bit_equal(self, copy.state_dict(), net.state_dict())

    def test_keys_follow_layer_order(self):
        self.assertEqual(
            list(self.two_layer_net().state_dict()),
            [
                "0.weight.mu",
                "0.weight.var",
                "0.bias.mu",
                "0.bias.var",
                "1.weight.mu",
                "1.weight.var",
            ],
        )

    def test_failed_load_leaves_the_net_unchanged(self):
        net = self.two_layer_net()
        before = net.state_dict()
        good = self.two_layer_net().state_dict()
        cases = {
            "missing": {k: v for k, v in good.items() if k != "0.bias.var"},
            "unexpected": dict(good, **{"1.bias.mu": np.zeros(3)}),
            "shape": dict(good, **{"0.weight.mu": np.zeros((5, 4))}),
        }
        for message, state_dict in cases.items():
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message):
                    net.load_state_dict(state_dict)
                assert_state_dicts_bit_equal(self, net.state_dict(), before)


class TestStateDictCpu(StateDictTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestStateDictCuda(StateDictTests, unittest.TestCase):
    device = "cuda"
