"""Float64 reference for the output deltas of the observation models
(design 5.7, legacy base_output_updater.cpp).

The delta is that of the output itself: legacy multiplies it by the jcb of
the output, which a stealth act applies in its own backward pass. An element
whose delta is not finite, or whose observation is NaN, gets 0.
"""

import numpy as np


def _zero_where(invalid, *deltas):
    return tuple(np.where(invalid, 0.0, d) for d in deltas)


def gaussian(mu, var, y, var_obs):
    """y ~ N(output, var_obs): dmu = (y - mu) / S, dvar = -1 / S,
    S = var + var_obs."""
    mu, var, y, var_obs = (
        np.asarray(x, np.float64) for x in (mu, var, y, var_obs)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        dmu = (y - mu) / (var + var_obs)
        dvar = -1.0 / (var + var_obs)
    invalid = np.isnan(y) | ~np.isfinite(dmu) | ~np.isfinite(dvar)
    return _zero_where(invalid, dmu, dvar)


def from_grad(var, grad, fisher):
    """dmu = g / (1 + P var), dvar = -P / (1 + P var)."""
    var, grad, fisher = (np.asarray(x, np.float64) for x in (var, grad, fisher))
    dmu = grad / (1.0 + fisher * var)
    dvar = -fisher / (1.0 + fisher * var)
    invalid = ~np.isfinite(dmu) | ~np.isfinite(dvar)
    return _zero_where(invalid, dmu, dvar)
