"""Float64 reference for the activations (design sec 2).

ReLU, LeakyReLU, Sigmoid, Tanh and Softplus are linearized at the mean:
mu_out = f(mu), jcb = f'(mu), var_out = jcb^2 var. The mixture acts and
EvenExp give the exact moments of f(z), z ~ N(mu, var), and
jcb = Cov(z, f(z)) / var.

Softmax, Remax and ClosedFormSoftmax act on each row. Their backward applies
the expected row Jacobian J = (I - mu_out 1^T) diag(rho) (Goulet, Nguyen and
Florensa-Montilla 2026, "Low-rank Stein Jacobians for normalization layers",
eq. 4, 5, 7).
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


def _row_sum(x):
    return x.sum(axis=-1, keepdims=True)


def _softmax(mu, var):
    """Linearized at the mean; the shift by the row's largest mu adds the
    variance of that element to each element's (legacy)."""
    first_max = np.argmax(mu, axis=-1)[..., None]
    var_max = np.take_along_axis(var, first_max, axis=-1)
    e = np.exp(mu - np.take_along_axis(mu, first_max, axis=-1))
    p = e / _row_sum(e)
    slope = p * (1.0 - p)
    return p, slope**2 * (var + var_max), p


def _log_moments(mu, var):
    """Mean and var of log X for a log-normal X of mean mu, var var."""
    var_log = np.log1p(var / mu**2)
    return np.log(mu) - 0.5 * var_log, var_log


def _remax(mu, var):
    """M = MixtureReLU(z), A = M / sum(M) with M and sum(M) log-normal."""
    mu_m, var_m, cdf = _closed_form("mixture_relu", mu, var)
    mu_sum, var_sum = _row_sum(mu_m), _row_sum(var_m)
    mu_log_m, var_log_m = _log_moments(mu_m, var_m)
    mu_log_sum, var_log_sum = _log_moments(mu_sum, var_sum)
    cov_log_m_sum = np.log1p(var_m / (mu_sum * mu_m))
    var_log_a = var_log_m + var_log_sum - 2.0 * cov_log_m_sum
    mu_a = np.maximum(
        np.exp(mu_log_m - mu_log_sum + 0.5 * var_log_a), MIXTURE_FLOOR
    )
    p = mu_a / _row_sum(mu_a)
    var_a = np.minimum(np.expm1(var_log_a) * p**2, p * (1.0 - p))
    return p, var_a, cdf / mu_sum


# ClosedFormSoftmax keeps its mean in [floor, 1] and its variance at or above
# the floor, as legacy CUDA.
CLOSED_FORM_SOFTMAX_FLOOR = 1e-5


def _closed_form_softmax(mu, var):
    """E = exp(z) and sum(E) log-normal; A = E / sum(E), not normalized."""
    mu_e = np.exp(mu + 0.5 * var)
    var_e = np.exp(2.0 * mu + var) * np.expm1(var)
    mu_sum = _row_sum(mu_e)
    mu_log_sum, var_log_sum = _log_moments(mu_sum, _row_sum(var_e))
    cov_log_e_sum = np.log1p(var_e / (mu_sum * mu_e))
    var_log_a = var + var_log_sum - 2.0 * cov_log_e_sum
    mu_a = np.clip(
        np.exp(mu - mu_log_sum + 0.5 * var_log_a),
        CLOSED_FORM_SOFTMAX_FLOOR,
        1.0,
    )
    var_a = np.maximum(np.expm1(var_log_a) * mu_a**2, CLOSED_FORM_SOFTMAX_FLOOR)
    return mu_a, var_a, mu_a


ROW_ACTS = {
    "softmax": _softmax,
    "remax": _remax,
    "closed_form_softmax": _closed_form_softmax,
}


def row_fwd(name, mu, var):
    """An act of each row (the last dimension). Returns mu_out, var_out and
    rho of the row Jacobian J = (I - mu_out 1^T) diag(rho)."""
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    return ROW_ACTS[name](mu, var)


def row_jacobian(mu_out, rho):
    """J[..., i, j] = E[d out_i / d in_j] of each row, (rows, n, n)."""
    n = mu_out.shape[-1]
    return (np.eye(n) - mu_out[..., :, None]) * rho[..., None, :]


def row_input_delta(dmu, dvar, mu_out, rho):
    """dmu_in = J^T dmu, dvar_in = (J^2)^T dvar, from the rank-1 form of J."""
    dmu = np.asarray(dmu, dtype=np.float64)
    dvar = np.asarray(dvar, dtype=np.float64)
    dmu_in = rho * (dmu - _row_sum(mu_out * dmu))
    dvar_in = rho**2 * (
        (1.0 - 2.0 * mu_out) * dvar + _row_sum(mu_out**2 * dvar)
    )
    return dmu_in, dvar_in
