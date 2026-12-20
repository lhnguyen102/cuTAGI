import cutagi_stealth
import numpy as np

from pytagi.stealth.moments import Moments, MomentsDelta


class Sequential:
    """A chain of layers: the output of each is the input of the next."""

    def __init__(self, *layers):
        self.layers = layers
        self._cpp_backend = cutagi_stealth.Net(
            [layer._cpp_backend for layer in layers]
        )

    def to_device(self, device: str):
        """Moves the parameters to "cpu" or "cuda". A new net is on the CPU."""
        self._cpp_backend.to_device(device)

    def __call__(
        self, mu_x: np.ndarray, var_x: np.ndarray | None = None
    ) -> Moments:
        """Forward pass. Without var_x the input has zero variance."""
        return Moments(*self._cpp_backend.forward(mu_x, var_x))

    @property
    def input_state_update(self) -> bool:
        """Whether backward also computes input_delta. Off by default."""
        return self._cpp_backend.input_state_update

    @input_state_update.setter
    def input_state_update(self, value: bool):
        self._cpp_backend.input_state_update = value

    def set_delta_z(self, delta_mu: np.ndarray, delta_var: np.ndarray):
        """Sets the output delta of the last forward pass, in its shape."""
        self._cpp_backend.set_delta_z(delta_mu, delta_var)

    def backward(self):
        """Computes the parameter deltas from the output delta."""
        self._cpp_backend.backward()

    def input_delta(self) -> MomentsDelta:
        """Delta of the net input from the last backward pass."""
        return MomentsDelta(*self._cpp_backend.input_delta())
