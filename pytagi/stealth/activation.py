"""Activations of each element alone, linearized at the mean.

For an input z ~ N(mu, var): mu_out = f(mu), var_out = f'(mu)^2 var. The
backward pass scales the delta of the output by f'(mu), dvar by f'(mu)^2.
"""

import cutagi_stealth


class _ElementwiseAct:
    _act: cutagi_stealth.Act

    def __init__(self):
        self._cpp_backend = cutagi_stealth.ElementwiseAct(self._act)


class ReLU(_ElementwiseAct):
    """max(0, x)."""

    _act = cutagi_stealth.Act.relu


class LeakyReLU(_ElementwiseAct):
    """x for x > 0, else 0.1 x."""

    _act = cutagi_stealth.Act.leaky_relu


class Sigmoid(_ElementwiseAct):
    """1 / (1 + exp(-x))."""

    _act = cutagi_stealth.Act.sigmoid


class Tanh(_ElementwiseAct):
    """tanh(x)."""

    _act = cutagi_stealth.Act.tanh


class Softplus(_ElementwiseAct):
    """log(1 + exp(x))."""

    _act = cutagi_stealth.Act.softplus
