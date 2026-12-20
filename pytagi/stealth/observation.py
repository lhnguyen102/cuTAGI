"""How net.observe turns an observation of the output into its delta.

The delta is the Kalman gain times the innovation, for the output itself; the
act of the output applies its own jcb in backward. An element whose delta is
not finite, or whose observation is NaN, gets 0.
"""

from collections.abc import Callable

import cutagi_stealth
import numpy as np


def _float32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


class ObservationModel:
    """Build one with gaussian, heteroscedastic, hrc or from_grad."""

    def __init__(
        self,
        make: Callable[[np.ndarray | None], object],
        indices: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self._make = make
        self._indices = indices

    def indices(self, y: np.ndarray) -> np.ndarray:
        """The output units that y observes: hrc only."""
        if self._indices is None:
            raise ValueError("only hrc observes a subset of the output units")
        return self._indices(y)

    @staticmethod
    def gaussian(var) -> "ObservationModel":
        """y ~ N(output, var): dmu = (y - mu) / (var_out + var),
        dvar = -1 / (var_out + var).

        Args:
            var: Observation noise variance, a float or an array that
                broadcasts to the shape of y.
        """

        def make(y):
            y = _float32(y)
            return cutagi_stealth.Gaussian(
                y, np.broadcast_to(_float32(var), y.shape)
            )

        return ObservationModel(make)

    @staticmethod
    def heteroscedastic() -> "ObservationModel":
        """The output holds (mean, noise variance) pairs along its last
        dimension, the variance from EvenExp; y has one value per pair,
        y ~ N(mean, noise variance). The noise variance is learned too
        (AGVI): its delta comes from the posterior of the squared error.
        An infinite y gives 0, as legacy."""

        def make(y):
            return cutagi_stealth.Heteroscedastic(_float32(y))

        return ObservationModel(make)

    @staticmethod
    def hrc(num_classes: int, var) -> "ObservationModel":
        """Hierarchical softmax: the output has one unit per node of a binary
        tree over num_classes, and y holds one class id per token. Each class
        is the path of num_levels = ceil(log2(num_classes)) units, observed
        at +1 or -1 on each as gaussian(var); every other unit gets 0. The
        output has the shape of y plus a last dimension of num_units, the
        largest unit id.

        indices(y) gives the 1-based unit ids of each path, shape
        y.shape + (num_levels,), as legacy Utils.label_to_obs.

        Args:
            num_classes: Number of classes, 2 to 2^24.
            var: Observation noise variance, a float or an array that
                broadcasts to y.shape + (num_levels,).
        """

        def indices(y):
            return cutagi_stealth.hrc_path_units(num_classes, _float32(y))

        def make(y):
            labels = _float32(y)
            num_levels = cutagi_stealth.hrc_num_levels(num_classes)
            return cutagi_stealth.Hrc(
                num_classes,
                labels,
                np.broadcast_to(_float32(var), (*labels.shape, num_levels)),
            )

        return ObservationModel(make, indices)

    @staticmethod
    def from_grad(grad, fisher) -> "ObservationModel":
        """Any likelihood p(y | output), from its gradient and Fisher
        information at the output mean: dmu = grad / (1 + fisher var_out),
        dvar = -fisher / (1 + fisher var_out). gaussian(var) is
        from_grad((y - mu) / var, 1 / var). net.observe takes y = None.

        Args:
            grad: d log p(y | output) / d mu, in the shape of the output.
            fisher: Fisher information, >= 0: a float or an array that
                broadcasts to the shape of grad.
        """

        def make(y):
            if y is not None:
                raise ValueError("from_grad observes no y: pass None")
            grad_array = _float32(grad)
            return cutagi_stealth.FromGrad(
                grad_array,
                np.broadcast_to(_float32(fisher), grad_array.shape),
            )

        return ObservationModel(make)
