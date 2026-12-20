"""Float64 reference for the parameter step (design 5.9, legacy base_layer.cpp)."""

import numpy as np

VAR_FLOOR = 1e-5


def default_cap_factor(batch_size):
    if batch_size == 1:
        return 0.1
    return 2.0 if batch_size < 256 else 3.0


def var_decay_factor(tau, num_steps):
    """Multiplier of the variance at step num_steps (from 0), no floor."""
    return (tau + num_steps) / (tau + num_steps + 1.0)


def step(mu, var, dmu, dvar, cap_factor, var_factor=1.0):
    """Each delta is clipped to sqrt(var) / cap_factor, var before the step."""
    mu, var, dmu, dvar = (
        np.asarray(x, np.float64) for x in (mu, var, dmu, dvar)
    )
    largest = np.sqrt(var) / cap_factor
    new_mu = mu + np.sign(dmu) * np.minimum(np.abs(dmu), largest)
    new_var = var + np.sign(dvar) * np.minimum(np.abs(dvar), largest)
    new_var = np.where(new_var <= 0.0, VAR_FLOOR, new_var)
    return new_mu, new_var * var_factor
