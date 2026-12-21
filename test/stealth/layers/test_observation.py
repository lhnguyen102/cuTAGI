import unittest
from test.stealth.devices import requires_cuda
from test.stealth.legacy_map import copy_linear_params, legacy_linear_params
from test.stealth.ref64 import observation as ref64_observation
from test.stealth.tolerance import (
    RTOL,
    assert_obs_delta_close,
    assert_step_close,
)

import cutagi
import numpy as np

import pytagi
import pytagi.nn as legacy_nn
from pytagi import Utils
from pytagi.stealth import (
    Linear,
    Module,
    Moments,
    ObservationModel,
    ReLU,
    Sequential,
)

SHAPE = (5, 13)


class TwoReadouts(Module):
    """A trunk Linear(6, 8) + ReLU read by one Linear head per size."""

    def __init__(self, sizes):
        self.trunk = Linear(6, 8)
        self.relu = ReLU()
        self.head_a, self.head_b = (Linear(8, size) for size in sizes)

    @property
    def heads(self):
        return [self.head_a, self.head_b]

    def params(self):
        """(mu, var) of each weight and bias: trunk, head a, head b."""
        return [
            (param.mu, param.var)
            for layer in [self.trunk, *self.heads]
            for param in [layer.weight, layer.bias]
        ]

    def forward(self, x):
        h = self.relu(self.trunk(x))
        return self.head_a(h), self.head_b(h)


def output_delta(device, out, observe):
    """The output delta that observe(net) writes for the output out. A
    Sequential without layers passes its input through, so its input delta
    is that output delta."""
    net = Sequential()
    net.to_device(device)
    net.input_state_update = True
    net(out.mu, out.var)
    observe(net)
    net.backward()
    delta = net.input_delta()
    return delta.dmu, delta.dvar


def observed_delta(device, out, y, model):
    """The output delta that net.observe(y, model) writes."""
    return output_delta(device, out, lambda net: net.observe(y, model))


def legacy_states(out):
    """Legacy output states with jcb 1: legacy multiplies the delta by the
    jcb of the output, which a stealth act applies in its own backward."""
    states = cutagi.BaseHiddenStates(out.mu.size, out.mu.shape[0])
    states.mu_a = out.mu.ravel().tolist()
    states.var_a = out.var.ravel().tolist()
    return states


def legacy_gaussian(out, y, var_obs):
    delta = cutagi.BaseDeltaStates(out.mu.size, out.mu.shape[0])
    legacy_nn.OutputUpdater("cpu").update(
        legacy_states(out), y.ravel(), var_obs.ravel(), delta
    )
    return tuple(
        np.reshape(d, out.mu.shape) for d in (delta.delta_mu, delta.delta_var)
    )


def legacy_heteroscedastic(out, y):
    delta = cutagi.BaseDeltaStates(out.mu.size, out.mu.shape[0])
    legacy_nn.OutputUpdater("cpu").update_heteros(
        legacy_states(out), y.ravel(), delta
    )
    return tuple(
        np.reshape(d, out.mu.shape) for d in (delta.delta_mu, delta.delta_var)
    )


def legacy_hrc(out, num_classes, labels, var_obs):
    y, idx, _ = Utils().label_to_obs(labels.astype(np.int32), num_classes)
    delta = cutagi.BaseDeltaStates(out.mu.size, out.mu.shape[0])
    legacy_nn.OutputUpdater("cpu").update_using_indices(
        legacy_states(out), y, var_obs.ravel(), idx, delta
    )
    return tuple(
        np.reshape(d, out.mu.shape) for d in (delta.delta_mu, delta.delta_var)
    )


def softmax(logits):
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def random_output(rng, shape=SHAPE):
    mu = rng.normal(size=shape).astype(np.float32)
    var = rng.uniform(0.01, 2.0, size=shape).astype(np.float32)
    return Moments(mu, var)


class ObservationTests:
    device: str

    def test_gaussian_matches_legacy_and_ref64(self):
        rng = np.random.default_rng(0)
        out = random_output(rng)
        y = rng.normal(size=SHAPE).astype(np.float32)
        var_obs = rng.uniform(0.01, 1.0, size=SHAPE).astype(np.float32)
        y[0, :3] = np.nan
        out.var[1, :4] = var_obs[1, :4] = 0.0
        y[1, :2] = out.mu[1, :2]

        new = observed_delta(
            self.device, out, y, ObservationModel.gaussian(var_obs)
        )

        ref = ref64_observation.gaussian(out.mu, out.var, y, var_obs)
        self.assertTrue(
            (ref[0][0, :3] == 0).all() and (ref[0][1, :4] == 0).all()
        )
        assert_obs_delta_close(new, ref)
        assert_obs_delta_close(new, legacy_gaussian(out, y, var_obs))

    def test_from_grad_of_the_gaussian_score_equals_gaussian(self):
        rng = np.random.default_rng(1)
        out = random_output(rng)
        y = rng.normal(size=SHAPE).astype(np.float32)
        var_obs = rng.uniform(0.01, 1.0, size=SHAPE).astype(np.float32)
        grad = (y.astype(np.float64) - out.mu) / var_obs
        fisher = 1.0 / var_obs.astype(np.float64)

        new = observed_delta(
            self.device, out, None, ObservationModel.from_grad(grad, fisher)
        )

        gaussian = observed_delta(
            self.device, out, y, ObservationModel.gaussian(var_obs)
        )
        assert_obs_delta_close(new, gaussian)

    def test_from_grad_matches_ref64_and_zero_grad_and_fisher_give_zero(self):
        rng = np.random.default_rng(2)
        out = random_output(rng)
        out.var[0] = rng.uniform(0.0, 1e3, size=SHAPE[1])
        grad = rng.normal(size=SHAPE).astype(np.float32)
        fisher = rng.uniform(0.0, 1e3, size=SHAPE).astype(np.float32)
        grad[1] = fisher[1] = 0.0
        grad[2, :2] = [np.inf, np.nan]

        new = observed_delta(
            self.device, out, None, ObservationModel.from_grad(grad, fisher)
        )

        self.assertTrue((new[0][1:3, :2] == 0).all())
        self.assertTrue((new[0][1] == 0).all() and (new[1][1] == 0).all())
        self.assertTrue((new[1] <= 0).all())
        assert_obs_delta_close(
            new, ref64_observation.from_grad(out.var, grad, fisher)
        )

    def test_from_grad_with_negative_fisher_raises(self):
        out = random_output(np.random.default_rng(3))
        fisher = np.ones(SHAPE, np.float32)
        fisher[2, 4] = -1e-3
        with self.assertRaisesRegex(ValueError, "fisher"):
            observed_delta(
                self.device,
                out,
                None,
                ObservationModel.from_grad(np.zeros(SHAPE), fisher),
            )

    def test_one_step_with_positive_advantage_moves_policy_to_action(self):
        """Design 5.7 PPO readouts, beta A r = 1, unclipped."""
        rng = np.random.default_rng(4)
        x = rng.normal(size=(1, 6)).astype(np.float32)
        action, sigma2 = 2, 0.5

        def stepped(num_outputs, observation):
            net = Sequential(Linear(6, num_outputs))
            net.to_device(self.device)
            before = net(x).mu
            net.observe(None, observation(before))
            net.backward()
            net.step()
            return before, net(x).mu

        def discrete(logits):
            pi = softmax(logits.astype(np.float64))
            onehot = np.eye(4)[action]
            return ObservationModel.from_grad(onehot - pi, pi * (1 - pi))

        before, after = stepped(4, discrete)
        self.assertGreater(
            softmax(after)[0, action], softmax(before)[0, action]
        )

        def continuous(mu):
            return ObservationModel.from_grad(
                (action - mu) / sigma2, 1.0 / sigma2
            )

        before, after = stepped(1, continuous)
        self.assertLess(abs(after - action).item(), abs(before - action).item())

    def test_negative_advantage_equals_gaussian_at_mirrored_action(self):
        """Design 5.7: a continuous policy with A < 0 is observed at
        2 mu - a, R = sigma^2 / (beta |A| r)."""
        rng = np.random.default_rng(5)
        out = random_output(rng)
        action = rng.normal(size=SHAPE)
        sigma2, beta, advantage, ratio = 0.3, 0.5, -2.0, 1.1
        mu = out.mu.astype(np.float64)
        scale = beta * abs(advantage) * ratio / sigma2

        new = observed_delta(
            self.device,
            out,
            None,
            ObservationModel.from_grad(
                beta * advantage * ratio * (action - mu) / sigma2, scale
            ),
        )

        mirrored = observed_delta(
            self.device,
            out,
            2.0 * mu - action,
            ObservationModel.gaussian(1.0 / scale),
        )
        assert_obs_delta_close(new, mirrored)

    def test_heteroscedastic_matches_legacy(self):
        """out holds (mean, noise variance) pairs along its last dimension;
        the noise variance is the output of EvenExp, so positive."""
        rng = np.random.default_rng(6)
        out = random_output(rng, (SHAPE[0], 2 * SHAPE[1]))
        out.mu[:, 1::2] = rng.uniform(0.05, 2.0, size=SHAPE)
        y = rng.normal(size=SHAPE).astype(np.float32)
        y[0, :2] = np.nan
        y[1, :2] = np.inf

        new = observed_delta(
            self.device, out, y, ObservationModel.heteroscedastic()
        )

        self.assertTrue((new[0][:2, :4] == 0).all())
        assert_obs_delta_close(new, legacy_heteroscedastic(out, y))

    def test_hrc_matches_legacy_update_using_indices(self):
        rng = np.random.default_rng(8)
        for num_classes, num_tokens in [(10, 7), (50267, 4)]:
            with self.subTest(num_classes=num_classes):
                num_units = Utils().get_hierarchical_softmax(num_classes).len
                out = random_output(rng, (num_tokens, num_units))
                labels = rng.integers(0, num_classes, num_tokens)
                labels[1] = labels[0]
                path_units = ObservationModel.hrc(num_classes, 1.0).indices(
                    labels
                )
                var_obs = rng.uniform(0.01, 1.0, path_units.shape)
                var_obs = var_obs.astype(np.float32)
                root = 0
                out.var[0, root] = var_obs[0, 0] = 0.0
                model = ObservationModel.hrc(num_classes, var_obs)

                new = observed_delta(self.device, out, labels, model)

                legacy = legacy_hrc(out, num_classes, labels, var_obs)
                path = np.zeros(out.mu.shape, bool)
                np.put_along_axis(path, path_units - 1, True, 1)
                self.assertTrue((new[0][~path] == 0).all())
                self.assertTrue((new[1][path][1:] < 0).all())
                self.assertEqual(new[1][0, root], 0.0)
                assert_obs_delta_close(new, legacy)

    def test_observation_that_does_not_fit_the_output_raises(self):
        rng = np.random.default_rng(7)
        odd, even = random_output(rng, (5, 13)), random_output(rng, (5, 14))
        hrc_out = random_output(rng, (5, 11))
        cases = {
            "y shape": (odd, np.zeros((5, 12)), ObservationModel.gaussian(1.0)),
            "odd pairs": (
                odd,
                np.zeros((5, 6)),
                ObservationModel.heteroscedastic(),
            ),
            "pairs y shape": (
                even,
                np.zeros((5, 14)),
                ObservationModel.heteroscedastic(),
            ),
            "grad shape": (
                odd,
                None,
                ObservationModel.from_grad(odd.mu[:4], 1.0),
            ),
            "from_grad y": (
                odd,
                odd.mu,
                ObservationModel.from_grad(odd.mu, 1.0),
            ),
            "hrc width": (odd, np.zeros(5), ObservationModel.hrc(10, 1.0)),
            "hrc label": (
                hrc_out,
                np.array([0, 1, 2, 3, 10]),
                ObservationModel.hrc(10, 1.0),
            ),
            "hrc integer label": (
                hrc_out,
                np.array([0, 1, 2, 3, 0.5]),
                ObservationModel.hrc(10, 1.0),
            ),
            "hrc classes": (
                random_output(rng, (5, 1)),
                np.zeros(5),
                ObservationModel.hrc(1, 1.0),
            ),
        }
        for name, (out, y, model) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                observed_delta(self.device, out, y, model)

    def test_o7_two_readouts_equal_one_concatenated_readout_of_legacy(self):
        """Legacy has one readout: Linear(8, 5), whose rows are head a and
        head b of stealth; its output delta, set with set_delta_z, is the
        gaussian delta of the concatenated observations."""
        batch_size, sizes = 4, [3, 2]
        rng = np.random.default_rng(9)
        x = rng.normal(size=(batch_size, 6)).astype(np.float32)
        y = rng.normal(size=(batch_size, 5)).astype(np.float32)
        var_obs = rng.uniform(0.1, 1.0, size=(batch_size, 5))
        var_obs = var_obs.astype(np.float32)

        pytagi.manual_seed(0)
        legacy = legacy_nn.Sequential(
            legacy_nn.Linear(6, 8), legacy_nn.ReLU(), legacy_nn.Linear(8, 5)
        )
        legacy.to_device(self.device)
        legacy.preinit_layer()
        net = TwoReadouts(sizes)
        copy_linear_params(legacy.layers[0], net.trunk)
        readout = legacy_linear_params(legacy.layers[2], (5, 8))
        for head, rows in zip(net.heads, np.split(np.arange(5), [3])):
            head.weight = Moments(*(m[rows] for m in readout[0]))
            head.bias = Moments(*(m[rows] for m in readout[1]))
        net.to_device(self.device)
        before = net.params()

        net.input_state_update = True
        outputs = net(x)
        net.observe(
            {
                output: (y_part, ObservationModel.gaussian(var_part))
                for output, y_part, var_part in zip(
                    outputs,
                    np.split(y, [3], axis=1),
                    np.split(var_obs, [3], axis=1),
                )
            }
        )
        net.backward()
        net.step()

        legacy.input_state_update = True
        z = Moments(*(m.reshape(y.shape) for m in legacy(x)))
        delta = legacy_gaussian(z, y, var_obs)
        legacy.set_delta_z(*(d.ravel() for d in delta))
        legacy.backward()
        legacy_input_delta = legacy.get_input_states()
        legacy.step()
        legacy.params_to_host()
        legacy_readout = legacy_linear_params(legacy.layers[2], (5, 8))
        legacy_params = legacy_linear_params(legacy.layers[0], (8, 6)) + [
            tuple(m[rows] for m in param)
            for rows in np.split(np.arange(5), [3])
            for param in legacy_readout
        ]

        input_delta = net.input_delta()
        for new, ref in zip(
            [input_delta.dmu, input_delta.dvar], legacy_input_delta
        ):
            np.testing.assert_allclose(new, np.reshape(ref, x.shape), rtol=RTOL)
        for i, (b, new, ref) in enumerate(
            zip(before, net.params(), legacy_params)
        ):
            with self.subTest(param=i):
                assert_step_close(b, new, ref, 0.0, rtol=RTOL)

    def test_observe_before_forward_raises(self):
        net = Sequential(Linear(3, 2))
        net.to_device(self.device)
        with self.assertRaisesRegex(RuntimeError, "forward"):
            net.observe(np.zeros((1, 2)), ObservationModel.gaussian(1.0))


class TestHrcIndices(unittest.TestCase):
    def test_indices_equal_legacy_label_to_obs(self):
        for num_classes in [2, 10, 16, 50267]:
            with self.subTest(num_classes=num_classes):
                labels = np.arange(num_classes)
                _, legacy_idx, num_levels = Utils().label_to_obs(
                    labels.astype(np.int32), num_classes
                )

                idx = ObservationModel.hrc(num_classes, 1.0).indices(labels)

                self.assertEqual(idx.dtype, np.int32)
                self.assertEqual(idx.shape, (num_classes, num_levels))
                np.testing.assert_array_equal(idx.ravel(), legacy_idx)

    def test_indices_keep_the_shape_of_the_labels(self):
        labels = np.array([[3, 0, 9], [9, 1, 4]])
        idx = ObservationModel.hrc(10, 1.0).indices(labels)
        self.assertEqual(idx.shape, (2, 3, 4))
        np.testing.assert_array_equal(idx[0, 2], idx[1, 0])


class TestObservationCpu(ObservationTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestObservationCuda(ObservationTests, unittest.TestCase):
    device = "cuda"
