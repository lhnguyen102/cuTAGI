"""Copies legacy cuTAGI parameters into stealth layers (design 5.5).

Every difference in parameter layout between the two libraries belongs here.
"""

import numpy as np

from pytagi.stealth import Moments


def copy_linear_params(legacy_linear, linear):
    """The parameters of legacy_linear must be on the host."""
    out_in = linear.weight.mu.shape
    linear.weight = Moments(
        np.reshape(legacy_linear.mu_w, out_in),
        np.reshape(legacy_linear.var_w, out_in),
    )
    if linear.bias is not None:
        linear.bias = Moments(
            np.asarray(legacy_linear.mu_b), np.asarray(legacy_linear.var_b)
        )
