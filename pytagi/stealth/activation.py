"""Activations of each element alone.

For an input z ~ N(mu, var), ReLU to Softplus are linearized at the mean:
mu_out = f(mu), var_out = f'(mu)^2 var, jcb = f'(mu). The mixture acts and
EvenExp give the exact mean and variance of f(z) and jcb = Cov(z, f(z)) / var.
The backward pass scales the delta of the output by jcb, dvar by jcb^2.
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


class MixtureReLU(_ElementwiseAct):
    """max(0, z). Mean and variance at least 1e-6."""

    _act = cutagi_stealth.Act.mixture_relu


class MixtureSigmoid(_ElementwiseAct):
    """(clamp(z, -1, 1) + 1) / 2. Variance at least 1e-6."""

    _act = cutagi_stealth.Act.mixture_sigmoid


class MixtureTanh(_ElementwiseAct):
    """clamp(z, -1, 1). Variance at least 1e-6."""

    _act = cutagi_stealth.Act.mixture_tanh


class EvenExp(_ElementwiseAct):
    """exp(z) at the odd indices of the row-major input; the even indices
    pass through."""

    _act = cutagi_stealth.Act.even_exp
