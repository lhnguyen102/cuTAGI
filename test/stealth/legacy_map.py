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


def legacy_linear_params(legacy_linear, out_in):
    """[(mu, var) of the weight in shape out_in, (mu, var) of the bias].

    The parameters of legacy_linear must be on the host.
    """
    weight = (
        np.reshape(legacy_linear.mu_w, out_in),
        np.reshape(legacy_linear.var_w, out_in),
    )
    bias = (np.array(legacy_linear.mu_b), np.array(legacy_linear.var_b))
    return [weight, bias]


def _layer_path(legacy_key):
    """ "Linear.main.0.2" -> "0.main_block.2", "Linear.3" -> "3"."""
    _, *path = legacy_key.split(".")
    if path[0] in ("main", "shortcut"):
        branch, block, *index = path
        branch = "main_block" if branch == "main" else branch
        path = [block, branch, *index]
    return ".".join(path)


def state_dict_from_legacy(legacy_state_dict, net):
    """A stealth state_dict for net from a legacy one of Linear layers only.

    Legacy keys are "<layer type>.<index>", or "<layer type>.main.<block
    index>.<index>" and ".shortcut." inside a ResNetBlock, with (mu_w, var_w,
    mu_b, var_b) as flat lists; the shapes come from net.
    """
    shapes = {key: value.shape for key, value in net.state_dict().items()}
    state_dict = {}
    for legacy_key, (mu_w, var_w, mu_b, var_b) in legacy_state_dict.items():
        path = _layer_path(legacy_key)
        for name, mu, var in [("weight", mu_w, var_w), ("bias", mu_b, var_b)]:
            if len(mu) == 0:
                continue
            for moment, values in [("mu", mu), ("var", var)]:
                key = f"{path}.{name}.{moment}"
                state_dict[key] = np.reshape(
                    np.asarray(values, np.float32), shapes[key]
                )
    return state_dict
