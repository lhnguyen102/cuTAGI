"""Activation runs shared by the act tests: the act alone, and a
Linear -> act -> Linear pair, each in stealth and in legacy."""

from test.stealth.legacy_map import copy_linear_params
from test.stealth.ref64 import act as ref64_act
from test.stealth.ref64 import linear as ref64_linear
from types import SimpleNamespace

import numpy as np

import pytagi.nn as legacy_nn
from pytagi.stealth import Linear, Sequential

IN_SIZE, HIDDEN_SIZE, OUT_SIZE = 50, 30, 10


def random_moments(rng, shape, scale=1.0):
    mu = rng.normal(scale=scale, size=shape).astype(np.float32)
    var = (scale**2 * rng.uniform(0.01, 0.5, size=shape)).astype(np.float32)
    return mu, var


def stealth_act_fwd(act, device, mu, var):
    """mu, var and jcb of the act alone. jcb is the input delta of an output
    delta of ones."""
    net = Sequential(act())
    net.to_device(device)
    out = net(mu, var)
    net.input_state_update = True
    ones = np.ones_like(mu)
    net.set_delta_z(ones, ones)
    net.backward()
    return out.mu, out.var, net.input_delta().dmu


def legacy_act_fwd(legacy_act, device, mu, var):
    """Legacy reads the jcb of an act from the layer after it, so the act
    follows a Linear with weight I, variance 0 and no bias, which passes its
    input through unchanged."""
    size = mu.shape[1]
    net = legacy_nn.Sequential(
        legacy_nn.Linear(size, size, bias=False), legacy_act()
    )
    net.to_device(device)
    net.preinit_layer()
    identity = net.layers[0]
    identity.mu_w = np.eye(size, dtype=np.float32).ravel()
    identity.var_w = np.zeros(size * size, np.float32)
    net.params_to_device()
    mu_out, var_out = net(mu, var)
    net.output_to_host()
    jcb = np.array(net.output_z_buffer.jcb[: mu.size])
    return [moment.reshape(mu.shape) for moment in (mu_out, var_out, jcb)]


class PairCase:
    """Linear -> act -> Linear in both libraries with the same parameters.

    Legacy multiplies the jcb of the act inside the second Linear; stealth in
    the act. The input delta of the first Linear hides that difference.
    name: the act in ref64/act.py.
    """

    def __init__(self, name, stealth_act, legacy_act, device, batch_size):
        rng = np.random.default_rng(0)
        self.mu_x, self.var_x = random_moments(rng, (batch_size, IN_SIZE))
        self.dmu_z = rng.normal(size=(batch_size, OUT_SIZE)).astype(np.float32)
        self.dvar_z = -rng.uniform(
            0.01, 0.5, size=(batch_size, OUT_SIZE)
        ).astype(np.float32)
        self.params = [
            [
                *random_moments(rng, (out_size, in_size), in_size**-0.5),
                *random_moments(rng, (out_size,), in_size**-0.5),
            ]
            for in_size, out_size in [
                (IN_SIZE, HIDDEN_SIZE),
                (HIDDEN_SIZE, OUT_SIZE),
            ]
        ]
        self.name = name

        self.legacy_net = legacy_nn.Sequential(
            legacy_nn.Linear(IN_SIZE, HIDDEN_SIZE),
            legacy_act(),
            legacy_nn.Linear(HIDDEN_SIZE, OUT_SIZE),
        )
        self.legacy_net.to_device(device)
        self.legacy_net.preinit_layer()
        legacy_linears = [self.legacy_net.layers[i] for i in (0, 2)]
        for layer, (mu_w, var_w, mu_b, var_b) in zip(
            legacy_linears, self.params
        ):
            layer.mu_w, layer.var_w = mu_w.ravel(), var_w.ravel()
            layer.mu_b, layer.var_b = mu_b, var_b
        self.legacy_net.params_to_device()

        linears = [Linear(IN_SIZE, HIDDEN_SIZE), Linear(HIDDEN_SIZE, OUT_SIZE)]
        for legacy_layer, layer in zip(legacy_linears, linears):
            copy_linear_params(legacy_layer, layer)
        self.net = Sequential(linears[0], stealth_act(), linears[1])
        self.net.to_device(device)

    def input_delta(self):
        self.net(self.mu_x, self.var_x)
        self.net.input_state_update = True
        self.net.set_delta_z(self.dmu_z, self.dvar_z)
        self.net.backward()
        delta = self.net.input_delta()
        return delta.dmu, delta.dvar

    def legacy_input_delta(self):
        self.legacy_net(self.mu_x, self.var_x)
        self.legacy_net.input_state_update = True
        self.legacy_net.set_delta_z(self.dmu_z.ravel(), self.dvar_z.ravel())
        self.legacy_net.backward()
        delta = self.legacy_net.get_input_states()
        return [moment.reshape(self.mu_x.shape) for moment in delta]

    def ref64_input_delta(self):
        """The delta, and the operands of the tolerance of the first Linear's
        input delta: its output delta and weight."""
        (mu_w1, var_w1, mu_b1, var_b1), (mu_w2, *_) = self.params
        mu_z, var_z = ref64_linear.fwd(
            self.mu_x, self.var_x, mu_w1, var_w1, mu_b1, var_b1
        )
        dmu_a, dvar_a = ref64_linear.input_delta(self.dmu_z, self.dvar_z, mu_w2)
        if self.name in ref64_act.ROW_ACTS:
            mu_a, _, rho = ref64_act.row_fwd(self.name, mu_z, var_z)
            dmu_z, dvar_z = ref64_act.row_input_delta(dmu_a, dvar_a, mu_a, rho)
        else:
            _, _, jcb = ref64_act.fwd(self.name, mu_z, var_z)
            dmu_z, dvar_z = ref64_act.input_delta(dmu_a, dvar_a, jcb)
        delta = ref64_linear.input_delta(dmu_z, dvar_z, mu_w1)
        return delta, SimpleNamespace(dmu_z=dmu_z, mu_b=mu_w1)
