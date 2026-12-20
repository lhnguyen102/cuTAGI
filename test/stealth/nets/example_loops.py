"""What the copies of the example training loops share between the two
libraries."""

import pytagi
import pytagi.nn as legacy_nn
import pytagi.stealth as stealth_nn

SEED_FUNCTIONS = {
    legacy_nn: pytagi.manual_seed,
    stealth_nn: stealth_nn.manual_seed,
}


def predict(net, x, input_size):
    """Flat (mu, var) of the output, as legacy net(x) returns them for a
    flat x; stealth takes x as (rows, input_size) and returns Moments."""
    if isinstance(net, legacy_nn.Sequential):
        return net(x)
    out = net(x.reshape(-1, input_size))
    return out.mu.ravel(), out.var.ravel()
