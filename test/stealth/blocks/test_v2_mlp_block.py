"""V2 (design sec 9): one train step of an MLP residual block vs legacy."""

import unittest
from test.stealth.devices import requires_cuda
from test.stealth.legacy_map import state_dict_from_legacy
from test.stealth.tolerance import (
    V3_RTOL,
    assert_pair_close,
    assert_v3_param_close,
)

import numpy as np

import pytagi
import pytagi.nn as legacy_nn
from pytagi import stealth

BATCH_SIZE = 32
SIZE = 16
HIDDEN_SIZE = 24


def residual_block(nn, out_size):
    """A net of one block, from pytagi.nn or pytagi.stealth. The skip is the
    identity, or a Linear where the block changes the size."""
    main_block = nn.LayerBlock(
        nn.Linear(SIZE, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, out_size),
    )
    if out_size == SIZE:
        return nn.Sequential(nn.ResNetBlock(main_block))
    return nn.Sequential(
        nn.ResNetBlock(main_block, nn.LayerBlock(nn.Linear(SIZE, out_size)))
    )


def moments_by_param(state_dict):
    """{"0.main_block.0.weight": (mu, var), ...}"""
    return {
        key.removesuffix(".mu"): (
            mu,
            state_dict[key.removesuffix("mu") + "var"],
        )
        for key, mu in state_dict.items()
        if key.endswith(".mu")
    }


class V2MlpBlockTests:
    device: str

    def nets(self, out_size):
        """(legacy, stealth) with the same parameters."""
        pytagi.manual_seed(0)
        legacy = residual_block(legacy_nn, out_size)
        legacy.to_device(self.device)
        legacy.preinit_layer()
        net = residual_block(stealth, out_size)
        net.load_state_dict(state_dict_from_legacy(legacy.state_dict(), net))
        net.to_device(self.device)
        legacy.input_state_update = net.input_state_update = True
        return legacy, net

    def test_one_step_matches_legacy(self):
        for skip, out_size in [("identity", SIZE), ("linear", 10)]:
            with self.subTest(skip=skip):
                self.assert_step_matches_legacy(out_size)

    def assert_step_matches_legacy(self, out_size):
        legacy, net = self.nets(out_size)
        rng = np.random.default_rng(0)
        mu_x = rng.normal(size=(BATCH_SIZE, SIZE)).astype(np.float32)
        var_x = rng.uniform(0.1, 1.0, size=mu_x.shape).astype(np.float32)
        dmu_z = rng.normal(size=(BATCH_SIZE, out_size)).astype(np.float32)
        dvar_z = -rng.uniform(0.01, 0.5, size=dmu_z.shape).astype(np.float32)
        before = moments_by_param(net.state_dict())

        out = net(mu_x, var_x)
        net.set_delta_z(dmu_z, dvar_z)
        net.backward()
        net.step()
        legacy_out = legacy(mu_x, var_x)
        legacy.set_delta_z(dmu_z.ravel(), dvar_z.ravel())
        legacy.backward()
        legacy_input_delta = legacy.get_input_states()
        legacy.step()

        assert_pair_close(
            (out.mu, out.var),
            [np.reshape(x, dmu_z.shape) for x in legacy_out],
            rtol=V3_RTOL,
        )
        delta = net.input_delta()
        assert_pair_close(
            (delta.dmu, delta.dvar),
            [np.reshape(x, mu_x.shape) for x in legacy_input_delta],
            rtol=V3_RTOL,
        )
        new = moments_by_param(net.state_dict())
        expected = moments_by_param(
            state_dict_from_legacy(legacy.state_dict(), net)
        )
        self.assertEqual(new.keys(), expected.keys())
        for name in new:
            with self.subTest(param=name):
                assert_v3_param_close(before[name], new[name], expected[name])


class TestV2MlpBlockCpu(V2MlpBlockTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestV2MlpBlockCuda(V2MlpBlockTests, unittest.TestCase):
    device = "cuda"
