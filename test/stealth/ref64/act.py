"""Float64 reference for the elementwise activations (design sec 2).

ReLU, LeakyReLU, Sigmoid, Tanh and Softplus are linearized at the mean:
mu_out = f(mu), jcb = f'(mu), var_out = jcb^2 var. The mixture acts and
EvenExp give the exact moments of f(z), z ~ N(mu, var), and
jcb = Cov(z, f(z)) / var.
"""

import math

import numpy as np

LEAKY_RELU_SLOPE = 0.1
# Legacy keeps the mean of MixtureReLU and the variance of the three mixture
# acts at or above this.
MIXTURE_FLOOR = 1e-6

_erfc = np.vectorize(math.erfc, otypes=[np.float64])


def _normal_cdf(x):
    return 0.5 * _erfc(-x / math.sqrt(2.0))


def _normal_pdf(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _clamped_moments(mu, var, lo, hi=None):
    """Mean, var and jcb of clamp(z, lo, hi), z ~ N(mu, var); hi None = no
    upper bound. jcb = P(lo < z < hi) (Stein's lemma)."""
    std = np.sqrt(var)
    alpha = (lo - mu) / std
    mass_lo, pdf_lo = _normal_cdf(alpha), _normal_pdf(alpha)
    if hi is None:
        mass_hi = pdf_hi = hi_term = hi_sq_term = 0.0
        inside = _normal_cdf(-alpha)
    else:
        beta = (hi - mu) / std
        mass_hi, pdf_hi = _normal_cdf(-beta), _normal_pdf(beta)
        hi_term, hi_sq_term = hi * mass_hi, hi**2 * mass_hi
        inside = np.where(
            alpha > 0,
            _normal_cdf(-alpha) - mass_hi,
            _normal_cdf(beta) - mass_lo,
        )
    mean = lo * mass_lo + hi_term + mu * inside + std * (pdf_lo - pdf_hi)
    upper_pdf_term = 0.0 if hi is None else (mu + hi) * pdf_hi
    second = (
        lo**2 * mass_lo
        + hi_sq_term
        + (mu**2 + var) * inside
        + std * ((mu + lo) * pdf_lo - upper_pdf_term)
    )
    return mean, second - mean**2, inside


def _closed_form(name, mu, var):
    if name == "mixture_relu":
        mean, variance, jcb = _clamped_moments(mu, var, 0.0)
        return (
            np.maximum(mean, MIXTURE_FLOOR),
            np.maximum(variance, MIXTURE_FLOOR),
            jcb,
        )
    if name == "mixture_tanh":
        mean, variance, jcb = _clamped_moments(mu, var, -1.0, 1.0)
        return mean, np.maximum(variance, MIXTURE_FLOOR), jcb
    if name == "mixture_sigmoid":
        # (clamp(z, -1, 1) + 1) / 2
        mean, variance, jcb = _clamped_moments(mu, var, -1.0, 1.0)
        return (
            0.5 * mean + 0.5,
            np.maximum(0.25 * variance, MIXTURE_FLOOR),
            0.5 * jcb,
        )
    if name == "even_exp":
        # Elements at an even index of the row-major buffer pass through,
        # the others are exp(z), a log-normal.
        odd = (np.arange(mu.size) % 2 == 1).reshape(mu.shape)
        exp_mean = np.exp(mu + 0.5 * var)
        exp_var = np.exp(2.0 * mu + var) * np.expm1(var)
        return (
            np.where(odd, exp_mean, mu),
            np.where(odd, exp_var, var),
            np.where(odd, exp_mean, 1.0),
        )
    return None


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
    closed_form = _closed_form(name, mu, var)
    if closed_form is not None:
        return closed_form
    mu_out, jcb = _value_and_slope(name, mu)
    return mu_out, jcb**2 * var, jcb


def input_delta(dmu, dvar, jcb):
    dmu = np.asarray(dmu, dtype=np.float64)
    dvar = np.asarray(dvar, dtype=np.float64)
    return jcb * dmu, jcb**2 * dvar
