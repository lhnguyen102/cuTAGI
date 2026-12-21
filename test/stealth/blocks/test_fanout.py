"""Module nets with skips and several outputs (design sec 2, 5.6, 5.8)."""

import unittest
from test.stealth.devices import requires_cuda
from test.stealth.layers.test_observation import TwoReadouts
from test.stealth.tolerance import assert_bit_equal

import numpy as np

from pytagi.stealth import (
    Linear,
    Module,
    Moments,
    ObservationModel,
    ReLU,
    Sequential,
)


def normal(rng, *shape):
    return rng.normal(size=shape).astype(np.float32)


class Residual(Module):
    """y = ReLU(Linear(x)) + x."""

    def __init__(self, size):
        self.linear = Linear(size, size)
        self.relu = ReLU()

    def forward(self, x):
        return self.relu(self.linear(x)) + x


def copy_of(linear):
    out_size, in_size = linear.weight.mu.shape
    copy = Linear(in_size, out_size)
    copy.weight, copy.bias = linear.weight, linear.bias
    return copy


def observed_other(name):
    return "head" if name == "h" else "h"


def assert_delta_bit_equal(a, b):
    assert_bit_equal(a.dmu, b.dmu)
    assert_bit_equal(a.dvar, b.dvar)


class FanoutTests:
    device: str

    def ready(self, net):
        net.to_device(self.device)
        return net

    def test_residual_matches_the_example_of_design_sec_2(self):
        net = self.ready(Residual(1))
        net.linear.weight = Moments(np.array([[2.0]]), np.array([[0.01]]))
        net.linear.bias = Moments(np.array([0.0]), np.array([0.0]))
        net.input_state_update = True

        y = net(np.array([[1.0]]), np.array([[0.1]]))
        net.set_delta_z(np.array([[0.5]]), np.array([[-0.2]]))
        net.backward()

        np.testing.assert_allclose(
            [y.mu.item(), y.var.item()], [3.0, 0.511], rtol=1e-6
        )
        delta = net.input_delta()
        # dout through Add, plus W^T (jcb dout) through Linear: jcb = 1.
        np.testing.assert_allclose(
            [delta.dmu.item(), delta.dvar.item()], [1.5, -1.0], rtol=1e-6
        )

    def test_input_delta_is_the_sum_of_both_paths(self):
        """The plan adds the delta of the Linear path to that of the skip,
        so it equals the chain alone plus dout in float32."""
        rng = np.random.default_rng(0)
        net = self.ready(Residual(16))
        chain_linear = copy_of(net.linear)
        chain = self.ready(Sequential(chain_linear, ReLU()))
        x = Moments(normal(rng, 8, 16), normal(rng, 8, 16) ** 2)
        dout = (normal(rng, 8, 16), -normal(rng, 8, 16) ** 2)
        for each in [net, chain]:
            each.input_state_update = True
            each(x)
            each.set_delta_z(*dout)
            each.backward()

        chain_delta = chain.input_delta()
        delta = net.input_delta()
        assert_bit_equal(delta.dmu, dout[0] + chain_delta.dmu)
        assert_bit_equal(delta.dvar, dout[1] + chain_delta.dvar)
        assert_delta_bit_equal(
            net.linear.weight_delta, chain_linear.weight_delta
        )

    def test_skip_of_the_net_input_needs_no_input_delta(self):
        """With input_state_update off the skip's delta goes to a scratch
        slot; the plan keeps working when the flag turns on."""
        rng = np.random.default_rng(6)
        net = self.ready(Residual(16))
        chain_linear = copy_of(net.linear)
        chain = self.ready(Sequential(chain_linear, ReLU()))
        x = Moments(normal(rng, 8, 16), normal(rng, 8, 16) ** 2)
        dout = (normal(rng, 8, 16), -normal(rng, 8, 16) ** 2)
        for each in [net, chain]:
            each(x)
            each.set_delta_z(*dout)
            each.backward()
        assert_delta_bit_equal(
            net.linear.weight_delta, chain_linear.weight_delta
        )

        net.input_state_update = chain.input_state_update = True
        for each in [net, chain]:
            each.backward()
        delta = net.input_delta()
        assert_bit_equal(delta.dmu, dout[0] + chain.input_delta().dmu)
        self.assertEqual(net.debug_plan_builds, 1)

    def test_backward_twice_gives_the_same_deltas(self):
        rng = np.random.default_rng(7)
        net = self.ready(Residual(16))
        net.input_state_update = True
        net(normal(rng, 8, 16))
        net.set_delta_z(normal(rng, 8, 16), -normal(rng, 8, 16) ** 2)
        deltas = []
        for _ in range(2):
            net.backward()
            deltas.append((net.input_delta(), net.linear.weight_delta))
        for first, second in zip(*deltas):
            assert_delta_bit_equal(first, second)

    def test_an_output_read_by_a_node_sums_its_own_delta_and_the_node_s(self):
        """h is an output and the input of head: observing one of them with
        delta 0 equals the net that returns only the other."""

        class Both(Module):
            def __init__(self, keep):
                self.trunk, self.head = Linear(6, 8), Linear(8, 3)
                self._keep = keep

            def forward(self, x):
                h = self.trunk(x)
                outputs = {"h": h, "head": self.head(h)}
                return tuple(outputs[k] for k in self._keep)

        rng = np.random.default_rng(8)
        x, y = normal(rng, 4, 6), {
            "h": normal(rng, 4, 8),
            "head": normal(rng, 4, 3),
        }
        gaussian = ObservationModel.gaussian(0.5)
        both = self.ready(Both(["h", "head"]))
        both.input_state_update = True
        for observed in ["h", "head"]:
            with self.subTest(observed=observed):
                alone = self.ready(Both([observed]))
                for layer in ["trunk", "head"]:
                    copy = getattr(alone, layer)
                    copy.weight = getattr(both, layer).weight
                    copy.bias = getattr(both, layer).bias
                alone.input_state_update = True
                alone(x)
                alone.observe(y[observed], gaussian)
                alone.backward()
                outputs = dict(zip(["h", "head"], both(x)))
                no_delta = ObservationModel.from_grad(
                    np.zeros(outputs[observed_other(observed)].mu.shape), 0.0
                )
                both.observe(
                    {
                        outputs[observed]: (y[observed], gaussian),
                        outputs[observed_other(observed)]: (None, no_delta),
                    }
                )
                for _ in range(2):
                    both.backward()
                    assert_delta_bit_equal(
                        both.input_delta(), alone.input_delta()
                    )
                    assert_delta_bit_equal(
                        both.trunk.weight_delta, alone.trunk.weight_delta
                    )

    def test_an_input_no_output_reads_has_delta_zero(self):
        class SecondInput(Module):
            def __init__(self):
                self.linear = Linear(3, 3)
                self._read_second = True

            def forward(self, x, second):
                h = self.linear(x)
                return h + second if self._read_second else h

        rng = np.random.default_rng(9)
        net = self.ready(SecondInput())
        net.input_state_update = True
        for batch_size in [4, 2]:
            x, second = (
                Moments(normal(rng, batch_size, 3), None) for _ in "ab"
            )
            net(x, second)
            net.set_delta_z(*[normal(rng, batch_size, 3)] * 2)
            net.backward()
            net._read_second = False
        second_delta = net.input_delta()[1]
        self.assertFalse(second_delta.dmu.any() or second_delta.dvar.any())

    def test_several_outputs_come_back_as_a_tuple(self):
        net = self.ready(TwoReadouts([3, 2]))
        a, b = net(normal(np.random.default_rng(1), 4, 6))
        self.assertEqual((a.mu.shape, b.mu.shape), ((4, 3), (4, 2)))

    def test_an_unobserved_output_has_delta_zero(self):
        rng = np.random.default_rng(2)
        x, y_a = normal(rng, 4, 6), normal(rng, 4, 3)
        net = self.ready(TwoReadouts([3, 2]))
        gaussian = ObservationModel.gaussian(0.5)
        no_delta = ObservationModel.from_grad(np.zeros((4, 2)), 0.0)

        a, b = net(x)
        net.observe({a: (y_a, gaussian), b: (None, no_delta)})
        net.backward()
        trunk_delta = net.trunk.weight_delta
        a, _ = net(x)
        net.observe({a: (y_a, gaussian)})
        net.backward()

        assert_delta_bit_equal(net.trunk.weight_delta, trunk_delta)
        self.assertFalse(net.head_b.weight_delta.dmu.any())

    def test_observe_needs_the_outputs_of_the_last_forward_pass(self):
        net = self.ready(TwoReadouts([3, 2]))
        x = normal(np.random.default_rng(3), 4, 6)
        a, _ = net(x)
        net(x)
        with self.assertRaisesRegex(ValueError, "not an output"):
            net.observe({a: (np.zeros((4, 3)), ObservationModel.gaussian(1.0))})
        with self.assertRaisesRegex(ValueError, "several outputs"):
            net.set_delta_z(np.zeros((4, 3)), np.zeros((4, 3)))

    def test_var_decay_skips_every_readout(self):
        """Readouts: layers with parameters that feed no other one."""
        net = self.ready(TwoReadouts([3, 2]))
        net.set_var_decay(tau=1.0)
        a, b = net(normal(np.random.default_rng(4), 4, 6))
        no_delta = [
            ObservationModel.from_grad(np.zeros(o.mu.shape), 0.0)
            for o in (a, b)
        ]
        before = {
            name: layer.weight.var
            for name, layer in net.named_layers()
            if isinstance(layer, Linear)
        }
        net.observe({a: (None, no_delta[0]), b: (None, no_delta[1])})
        net.backward()
        net.step()

        decayed = {
            name: not np.array_equal(net_layer.weight.var, before[name])
            for name, net_layer in net.named_layers()
            if isinstance(net_layer, Linear)
        }
        self.assertEqual(
            decayed, {"trunk": True, "head_a": False, "head_b": False}
        )

    def test_state_dict_names_parameters_by_layer_path(self):
        class Net(Module):
            def __init__(self):
                self.block = Residual(3)
                self.out = Sequential(ReLU(), Linear(3, 2))

            def forward(self, x):
                return self.out(self.block(x))

        keys = list(self.ready(Net()).state_dict())
        self.assertEqual(
            keys,
            [
                f"{p}.{n}.{m}"
                for p in ["block.linear", "out.1"]
                for n in ["weight", "bias"]
                for m in ["mu", "var"]
            ],
        )

    def test_a_layer_with_parameters_runs_once_per_forward_pass(self):
        class Twice(Module):
            def __init__(self):
                self.linear = Linear(3, 3)

            def forward(self, x):
                return self.linear(self.linear(x))

        with self.assertRaisesRegex(ValueError, "runs once"):
            self.ready(Twice())(np.zeros((2, 3), np.float32))

    def test_a_layer_whose_output_is_unused_gets_delta_zero(self):
        class Unused(Module):
            def __init__(self):
                self.used = Linear(3, 3)
                self.unused = Linear(3, 3)
                self._read_unused = True

            def forward(self, x):
                h, unused = self.used(x), self.unused(x)
                return h + unused if self._read_unused else h

        net = self.ready(Unused())
        rng = np.random.default_rng(5)
        dz = normal(rng, 2, 3)
        net(normal(rng, 2, 3))
        net.set_delta_z(dz, -(dz**2))
        net.backward()
        self.assertTrue(net.unused.weight_delta.dmu.any())

        net._read_unused = False
        # A new batch size: plans are cached per input shape, so it traces again.
        net(normal(rng, 4, 3))
        net.set_delta_z(*[np.ones((4, 3), np.float32)] * 2)
        net.backward()
        self.assertFalse(net.unused.weight_delta.dmu.any())


class TestFanoutCpu(FanoutTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestFanoutCuda(FanoutTests, unittest.TestCase):
    device = "cuda"
