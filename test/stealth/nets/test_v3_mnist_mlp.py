"""V3 (design sec 9): one train step of the MNIST MLP vs legacy."""

import unittest
from test.stealth.devices import requires_cuda
from test.stealth.legacy_map import copy_linear_params, legacy_linear_params
from test.stealth.tolerance import assert_v3_param_close

import numpy as np

import pytagi
import pytagi.nn as legacy_nn
from pytagi.stealth import Linear, ReLU, Sequential

LAYER_SIZES = [(784, 100), (100, 100), (100, 10)]
BATCH_SIZE = 64
MNIST_IMAGES = "data/mnist/train-images-idx3-ubyte"


def mnist_batch():
    """The first BATCH_SIZE training images, pixels scaled to [0, 1]."""
    pixels = np.fromfile(
        MNIST_IMAGES, dtype=np.uint8, count=BATCH_SIZE * 784, offset=16
    )
    return (pixels.reshape(BATCH_SIZE, 784) / 255.0).astype(np.float32)


def output_delta():
    rng = np.random.default_rng(0)
    shape = (BATCH_SIZE, LAYER_SIZES[-1][1])
    dmu = rng.normal(size=shape).astype(np.float32)
    dvar = -rng.uniform(0.01, 0.5, size=shape).astype(np.float32)
    return dmu, dvar


def with_relu_between(linears, relu):
    return [linears[0]] + [
        layer for linear in linears[1:] for layer in (relu(), linear)
    ]


class V3MnistMlpTests:
    device: str

    def setUp(self):
        """Both nets start from the legacy init of seed 0."""
        pytagi.manual_seed(0)
        self.legacy_net = legacy_nn.Sequential(
            *with_relu_between(
                [legacy_nn.Linear(i, o) for i, o in LAYER_SIZES],
                legacy_nn.ReLU,
            )
        )
        self.legacy_net.to_device(self.device)
        self.legacy_net.preinit_layer()
        self.legacy_linears = self.legacy_net.layers[::2]

        self.linears = [Linear(i, o) for i, o in LAYER_SIZES]
        for legacy_layer, layer in zip(self.legacy_linears, self.linears):
            copy_linear_params(legacy_layer, layer)
        self.net = Sequential(*with_relu_between(self.linears, ReLU))
        self.net.to_device(self.device)

    def params(self):
        """[weight, bias] (mu, var) per Linear."""
        return [
            [(p.mu, p.var) for p in [layer.weight, layer.bias]]
            for layer in self.linears
        ]

    def test_params_after_one_step_match_legacy(self):
        mu_x = mnist_batch()
        var_x = np.zeros_like(mu_x)
        dmu_z, dvar_z = output_delta()
        before = self.params()

        self.net(mu_x, var_x)
        self.net.set_delta_z(dmu_z, dvar_z)
        self.net.backward()
        self.net.step()
        new = self.params()

        self.legacy_net(mu_x, var_x)
        self.legacy_net.set_delta_z(dmu_z.ravel(), dvar_z.ravel())
        self.legacy_net.backward()
        self.legacy_net.step()
        self.legacy_net.params_to_host()
        legacy = [
            legacy_linear_params(layer, (out_size, in_size))
            for (in_size, out_size), layer in zip(
                LAYER_SIZES, self.legacy_linears
            )
        ]

        for i in range(len(LAYER_SIZES)):
            for name, j in [("weight", 0), ("bias", 1)]:
                with self.subTest(layer=i, param=name):
                    assert_v3_param_close(before[i][j], new[i][j], legacy[i][j])


class TestV3MnistMlpCpu(V3MnistMlpTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestV3MnistMlpCuda(V3MnistMlpTests, unittest.TestCase):
    device = "cuda"
