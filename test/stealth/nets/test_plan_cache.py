import unittest
from test.stealth.devices import requires_cuda
from test.stealth.tolerance import assert_bit_equal

import numpy as np

from pytagi.stealth import Linear, ObservationModel, ReLU, Sequential

MNIST_MLP_SIZES = [784, 100, 100, 10]
FLOAT_BYTES = 4


def normal(*shape):
    return np.random.default_rng(0).normal(size=shape).astype(np.float32)


def mnist_mlp():
    linears = [
        Linear(in_size, out_size)
        for in_size, out_size in zip(MNIST_MLP_SIZES, MNIST_MLP_SIZES[1:])
    ]
    return [linears[0]] + [
        layer for linear in linears[1:] for layer in (ReLU(), linear)
    ]


class PlanCacheTests:
    device: str

    def net(self, *layers):
        net = Sequential(*layers)
        net.to_device(self.device)
        return net

    def test_same_shapes_build_one_plan(self):
        net = self.net(Linear(7, 3))
        x = normal(5, 7)
        net(x)
        net(x)
        self.assertEqual(net.debug_plan_builds, 1)

    def test_each_batch_size_builds_one_plan(self):
        net = self.net(Linear(7, 3))
        for batch_size in [5, 8, 5, 8]:
            net(normal(batch_size, 7))
        self.assertEqual(net.debug_plan_builds, 2)

    def test_eval_after_train_builds_one_plan(self):
        net = self.net(Linear(7, 3), ReLU())
        x = normal(5, 7)
        train_output = net(x)
        net.eval()
        eval_output = net(x)
        net.train()
        net(x)
        self.assertEqual(net.debug_plan_builds, 2)
        assert_bit_equal(eval_output.mu, train_output.mu)
        assert_bit_equal(eval_output.var, train_output.var)

    def test_eval_forward_has_no_backward(self):
        net = self.net(Linear(7, 3))
        dz = normal(5, 3)
        net.eval()
        net(normal(5, 7))
        with self.assertRaisesRegex(RuntimeError, "eval"):
            net.observe(dz, ObservationModel.gaussian(1.0))
        with self.assertRaisesRegex(RuntimeError, "eval"):
            net.set_delta_z(dz, dz)
        with self.assertRaisesRegex(RuntimeError, "eval"):
            net.backward()

    def test_mnist_mlp_buffers_take_less_than_one_per_edge(self):
        """One buffer per edge would hold the moments of every edge and the
        delta of every edge but the input. Edges that no backward reads share
        buffers with later ones."""
        batch_size = 64
        net = self.net(*mnist_mlp())
        x, dz = normal(batch_size, 784), normal(batch_size, 10)
        net(x)
        net.set_delta_z(dz, -(dz**2))
        net.backward()

        edges = [784] + [s for s in MNIST_MLP_SIZES[1:-1] for _ in (0, 1)]
        edges += [10]
        moments_floats = 2 * batch_size * sum(edges)
        delta_floats = 2 * batch_size * sum(edges[1:])
        one_per_edge_bytes = FLOAT_BYTES * (moments_floats + delta_floats)
        self.assertLessEqual(net.debug_buffer_bytes, one_per_edge_bytes)


class TestPlanCacheCpu(PlanCacheTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestPlanCacheCuda(PlanCacheTests, unittest.TestCase):
    device = "cuda"
