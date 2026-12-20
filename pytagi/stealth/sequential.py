import functools

import cutagi_stealth
import numpy as np

from pytagi.stealth.moments import Moments, MomentsDelta
from pytagi.stealth.observation import ObservationModel


def _trace_chain(layers, input_shapes):
    """Records the layers as a chain on one input of input_shapes[0]."""
    tracer = cutagi_stealth.Tracer()
    edge = tracer.input(input_shapes[0])
    for layer in layers:
        edge = tracer.call(layer, [edge])
    tracer.output(edge)
    return tracer.finish()


class Sequential:
    """A chain of layers: the output of each is the input of the next.

    The first call for an input shape, in train or eval mode, traces the chain
    and plans its buffers; later calls with the same shape and mode reuse the
    plan.
    """

    def __init__(self, *layers):
        self.layers = layers
        cpp_layers = [layer._cpp_backend for layer in layers]
        self._cpp_backend = cutagi_stealth.Net(
            cpp_layers, functools.partial(_trace_chain, cpp_layers)
        )
        self._device = "cpu"
        self._output_shape = None

    def to_device(self, device: str):
        """Moves the parameters to "cpu" or "cuda". A new net is on the CPU."""
        self._cpp_backend.to_device(device)
        self._device = device

    @property
    def device(self) -> str:
        """ "cpu" or "cuda": where the parameters are."""
        return self._device

    def train(self):
        """Forward passes from now on are for training. The default."""
        self._cpp_backend.train()

    def eval(self):
        """Forward passes from now on are for evaluation: no observe,
        set_delta_z or backward after them, and they keep fewer buffers."""
        self._cpp_backend.eval()

    def __call__(
        self, mu_x: np.ndarray, var_x: np.ndarray | None = None
    ) -> Moments:
        """Forward pass. Without var_x the input has zero variance."""
        output = Moments(*self._cpp_backend.forward(mu_x, var_x))
        self._output_shape = output.mu.shape
        return output

    @property
    def output_shape(self) -> tuple[int, ...] | None:
        """Shape of the output of the last forward pass."""
        return self._output_shape

    @property
    def debug_plan_builds(self) -> int:
        """Number of plans traced and built so far."""
        return self._cpp_backend.debug_plan_builds

    @property
    def debug_buffer_bytes(self) -> int:
        """Bytes of the buffers that hold the edges between layers and their
        deltas, shared by all plans."""
        return self._cpp_backend.debug_buffer_bytes

    @property
    def output_z_buffer(self) -> "Sequential":
        """The net itself: legacy scripts pass it to OutputUpdater."""
        return self

    @property
    def input_delta_z_buffer(self) -> "Sequential":
        """The net itself: legacy scripts pass it to OutputUpdater."""
        return self

    @property
    def input_state_update(self) -> bool:
        """Whether backward also computes input_delta. Off by default."""
        return self._cpp_backend.input_state_update

    @input_state_update.setter
    def input_state_update(self, value: bool):
        self._cpp_backend.input_state_update = value

    def observe(self, y: np.ndarray | None, model: ObservationModel):
        """Sets the output delta of the last forward pass from an observation
        y of the output, as model describes it."""
        self._cpp_backend.observe(model._make(y))

    def set_delta_z(self, delta_mu: np.ndarray, delta_var: np.ndarray):
        """Sets the output delta of the last forward pass, in its shape."""
        self._cpp_backend.set_delta_z(delta_mu, delta_var)

    def backward(self):
        """Computes the parameter deltas from the output delta."""
        self._cpp_backend.backward()

    def input_delta(self) -> MomentsDelta:
        """Delta of the net input from the last backward pass."""
        return MomentsDelta(*self._cpp_backend.input_delta())

    def step(self):
        """Adds the parameter deltas of the last backward pass."""
        self._cpp_backend.step()

    def set_cap_factor(self, cap_factor: float):
        """Clips each parameter delta of step to sqrt(var) / cap_factor.

        By default cap_factor comes from the batch size: 0.1 for one sample,
        2 below 256, 3 from 256 on. 0 restores that default.
        """
        self._cpp_backend.set_cap_factor(cap_factor)

    def set_var_decay(self, tau: float, min_gain: float = 0.0):
        """Decays the weight variance of every layer but the last one with
        parameters as var_w(n) = var_w(0) / (1 + n / tau), n = number of steps.

        Args:
            tau: Decay timescale in steps. 0 disables the decay.
            min_gain: The decay stops once var_w(n) / var_w(0) reaches
                min_gain. 0 means no floor.
        """
        self._cpp_backend.set_var_decay(tau, min_gain)

    def state_dict(self) -> dict[str, np.ndarray]:
        """Parameters in layer order, named as torch.nn.Sequential names them
        plus ".mu" or ".var": "0.weight.mu" of shape (out, in)."""
        return self._cpp_backend.state_dict()

    def load_state_dict(self, state_dict: dict[str, np.ndarray]):
        """Raises ValueError, and changes nothing, if a name is missing or
        unexpected or a shape differs."""
        self._cpp_backend.load_state_dict(state_dict)
