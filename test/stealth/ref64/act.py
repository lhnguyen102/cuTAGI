"""Float64 reference for the elementwise activations (design sec 2).

Each is linearized at the mean: mu_out = f(mu), jcb = f'(mu),
var_out = jcb^2 var.
"""

import numpy as np

LEAKY_RELU_SLOPE = 0.1


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _value_and_slope(name, x):
    if name == "relu":
        return np.maximum(x, 0.0), (x > 0).astype(np.float64)
    if name == "leaky_relu":
        slope = np.where(x > 0, 1.0, LEAKY_RELU_SLOPE)
        return slope * x, slope
    if name == "sigmoid":
        s = _sigmoid(x)
        return s, s * (1.0 - s)
    if name == "tanh":
        t = np.tanh(x)
        return t, 1.0 - t**2
    if name == "softplus":
        return np.logaddexp(0.0, x), _sigmoid(x)
    raise ValueError(f"unknown activation {name}")


def fwd(name, mu, var):
    """Returns mu_out, var_out, jcb."""
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    mu_out, jcb = _value_and_slope(name, mu)
    return mu_out, jcb**2 * var, jcb


def input_delta(dmu, dvar, jcb):
    dmu = np.asarray(dmu, dtype=np.float64)
    dvar = np.asarray(dvar, dtype=np.float64)
    return jcb * dmu, jcb**2 * dvar
