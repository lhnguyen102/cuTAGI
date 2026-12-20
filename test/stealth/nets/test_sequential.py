import unittest
from test.stealth.devices import requires_cuda
from test.stealth.tolerance import assert_bit_equal

import numpy as np

from pytagi.stealth import Linear, Moments, Sequential


def normal(*shape):
    return np.random.default_rng(0).normal(size=shape).astype(np.float32)


def copy_of(linear, in_size, out_size):
    copy = Linear(in_size, out_size)
    copy.weight, copy.bias = linear.weight, linear.bias
    return copy


def assert_moments_bit_equal(a, b):
    assert_bit_equal(a.mu, b.mu)
    assert_bit_equal(a.var, b.var)


def assert_delta_bit_equal(a, b):
    assert_bit_equal(a.dmu, b.dmu)
    assert_bit_equal(a.dvar, b.dvar)


class SequentialTests:
    device: str

    def net(self, *layers):
        net = Sequential(*layers)
        net.to_device(self.device)
        return net

    def test_chain_equals_its_layers_run_one_by_one(self):
        first, second = Linear(20, 16), Linear(16, 8)
        first_alone = copy_of(first, 20, 16)
        second_alone = copy_of(second, 16, 8)
        chain = self.net(first, second)
        net_1, net_2 = self.net(first_alone), self.net(second_alone)
        x, dz = Moments(normal(32, 20), normal(32, 20) ** 2), normal(32, 8)

        hidden = net_1(x.mu, x.var)
        assert_moments_bit_equal(
            chain(x.mu, x.var), net_2(hidden.mu, hidden.var)
        )

        for net in [chain, net_1, net_2]:
            net.input_state_update = True
        chain.set_delta_z(dz, -(dz**2))
        chain.backward()
        net_2.set_delta_z(dz, -(dz**2))
        net_2.backward()
        hidden_delta = net_2.input_delta()
        net_1.set_delta_z(hidden_delta.dmu, hidden_delta.dvar)
        net_1.backward()

        assert_delta_bit_equal(chain.input_delta(), net_1.input_delta())
        for layer, alone in [(first, first_alone), (second, second_alone)]:
            assert_delta_bit_equal(layer.weight_delta, alone.weight_delta)
            assert_delta_bit_equal(layer.bias_delta, alone.bias_delta)

    def test_batch_size_may_change_between_passes(self):
        linear = Linear(7, 3)
        net = self.net(linear)
        for batch_size in [4, 64, 2]:
            with self.subTest(batch_size=batch_size):
                x, dz = normal(batch_size, 7), normal(batch_size, 3)
                fresh_linear = copy_of(linear, 7, 3)
                fresh_net = self.net(fresh_linear)
                assert_moments_bit_equal(net(x), fresh_net(x))
                for each in [net, fresh_net]:
                    each.set_delta_z(dz, -(dz**2))
                    each.backward()
                assert_delta_bit_equal(
                    linear.weight_delta, fresh_linear.weight_delta
                )

    def test_input_variance_defaults_to_zero(self):
        net = self.net(Linear(7, 3))
        x = normal(5, 7)
        net(x, np.ones_like(x))
        assert_moments_bit_equal(net(x), net(x, np.zeros_like(x)))

    def test_leading_dimensions_are_batch_dimensions(self):
        linear = Linear(7, 3)
        flat_linear = copy_of(linear, 7, 3)
        net, flat_net = self.net(linear), self.net(flat_linear)
        x, dz = normal(2, 5, 7), normal(2, 5, 3)

        z, flat_z = net(x, x**2), flat_net(
            x.reshape(10, 7), (x**2).reshape(10, 7)
        )
        self.assertEqual(z.mu.shape, (2, 5, 3))
        assert_bit_equal(z.mu.reshape(10, 3), flat_z.mu)
        assert_bit_equal(z.var.reshape(10, 3), flat_z.var)

        net.set_delta_z(dz, -(dz**2))
        net.backward()
        flat_net.set_delta_z(dz.reshape(10, 3), -(dz**2).reshape(10, 3))
        flat_net.backward()
        assert_delta_bit_equal(linear.weight_delta, flat_linear.weight_delta)

    def test_inputs_may_be_read_only(self):
        net = self.net(Linear(7, 3))
        x, dz = normal(5, 7), normal(5, 3)
        x.flags.writeable = dz.flags.writeable = False
        net(x, x)
        net.set_delta_z(dz, dz)

    def test_calls_out_of_order_are_errors(self):
        net = self.net(Linear(7, 3))
        dz = normal(5, 3)
        with self.assertRaisesRegex(RuntimeError, "forward first"):
            net.set_delta_z(dz, dz)
        net(normal(5, 7))
        with self.assertRaisesRegex(RuntimeError, "set_delta_z first"):
            net.backward()
        net.set_delta_z(dz, dz)
        net.backward()
        with self.assertRaisesRegex(RuntimeError, "input_state_update"):
            net.input_delta()

    def test_var_decay_of_hidden_weights_until_min_gain(self):
        """Zero output deltas: the step changes nothing but the decay.

        The legacy factor of step n is (tau + n) / (tau + n + 1) in float32.
        With tau = 1000 and min_gain 0.999 the decay stops after 2 steps,
        when tau / (tau + n) = 1000 / 1002 <= 0.999.
        """
        hidden, readout = Linear(4, 3), Linear(3, 2)
        before = [(p.mu, p.var) for p in [hidden.weight, hidden.bias]]
        before += [(p.mu, p.var) for p in [readout.weight, readout.bias]]
        net = self.net(hidden, readout)
        net.set_var_decay(1000.0, 0.999)
        x, zero = normal(5, 4), np.zeros((5, 2), np.float32)
        for _ in range(4):
            net(x)
            net.set_delta_z(zero, zero)
            net.backward()
            net.step()

        tau = np.float32(1000.0)
        decayed = before[0][1]
        for n in [0, 1]:
            decayed = decayed * ((tau + n) / (tau + n + 1))
        assert_bit_equal(hidden.weight.var, decayed)
        after = [hidden.weight, hidden.bias, readout.weight, readout.bias]
        for i, param in enumerate(after):
            with self.subTest(param=i):
                assert_bit_equal(param.mu, before[i][0])
                if i > 0:
                    assert_bit_equal(param.var, before[i][1])

    def test_step_needs_a_new_backward(self):
        net = self.net(Linear(7, 3))
        dz = normal(5, 3)
        net(normal(5, 7))
        with self.assertRaisesRegex(RuntimeError, "backward first"):
            net.step()
        net.set_delta_z(dz, dz)
        net.backward()
        net.step()
        with self.assertRaisesRegex(RuntimeError, "backward first"):
            net.step()
        net.backward()
        net.load_state_dict(net.state_dict())
        with self.assertRaisesRegex(RuntimeError, "backward first"):
            net.step()

    def test_cap_factor_0_restores_the_default(self):
        linear = Linear(7, 3)
        default_linear = copy_of(linear, 7, 3)
        x, dz = normal(5, 7), normal(5, 3)
        net, default_net = self.net(linear), self.net(default_linear)
        net.set_cap_factor(20.0)
        net.set_cap_factor(0.0)
        for each in [net, default_net]:
            each(x)
            each.set_delta_z(dz, -(dz**2))
            each.backward()
            each.step()
        assert_moments_bit_equal(linear.weight, default_linear.weight)

    def test_wrong_shapes_are_errors(self):
        linear = Linear(7, 3)
        net = self.net(linear)
        with self.assertRaisesRegex(ValueError, "last dimension"):
            net(normal(5, 8))
        with self.assertRaisesRegex(ValueError, "var_x"):
            net(normal(5, 7), normal(1, 7))
        net(normal(5, 7))
        with self.assertRaisesRegex(ValueError, "differ in shape"):
            net.set_delta_z(normal(5, 4), normal(5, 4))
        with self.assertRaisesRegex(ValueError, "mu"):
            linear.weight = Moments(normal(7, 3), normal(7, 3))


class TestSequentialCpu(SequentialTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestSequentialCuda(SequentialTests, unittest.TestCase):
    device = "cuda"

    def test_moving_between_devices_keeps_the_parameters(self):
        linear = Linear(7, 3)
        weight, bias = linear.weight, linear.bias
        net = Sequential(linear)
        for device in ["cuda", "cpu"]:
            with self.subTest(device=device):
                net.to_device(device)
                assert_moments_bit_equal(linear.weight, weight)
                assert_moments_bit_equal(linear.bias, bias)

    def test_move_requires_a_new_forward(self):
        net = self.net(Linear(7, 3))
        net(normal(5, 7))
        net.set_delta_z(normal(5, 3), normal(5, 3))
        net.to_device("cpu")
        with self.assertRaisesRegex(RuntimeError, "set_delta_z first"):
            net.backward()

    def test_layer_moved_by_another_net_is_an_error(self):
        linear = Linear(7, 3)
        net, other = Sequential(linear), Sequential(linear)
        x, dz = normal(5, 7), normal(5, 3)
        net(x)
        net.set_delta_z(dz, dz)
        other.to_device("cuda")
        with self.assertRaisesRegex(RuntimeError, "to_device"):
            net.backward()
        with self.assertRaisesRegex(RuntimeError, "to_device"):
            net(x)
        net.to_device("cpu")
        net(x)
