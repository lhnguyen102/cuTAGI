"""Legacy OutputUpdater for old training scripts: each method calls
net.observe with the matching ObservationModel."""

import numpy as np

from pytagi.stealth.observation import ObservationModel
from pytagi.stealth.sequential import Sequential


class OutputUpdater:
    """Takes the flat arrays of legacy scripts and reshapes them to the
    output of the net's last forward pass.

    output_states and delta_states are net.output_z_buffer and
    net.input_delta_z_buffer, both the net itself.
    """

    def __init__(self, model_device: str):
        self.device = model_device

    def update(
        self,
        output_states: Sequential,
        mu_obs: np.ndarray,
        var_obs: np.ndarray,
        delta_states: Sequential,
    ):
        """y ~ N(output, var_obs). Like legacy, reads only the first
        mu_obs.size values of var_obs."""
        shape = output_states.output_shape
        y = np.reshape(mu_obs, shape)
        var = np.reshape(np.ravel(var_obs)[: y.size], shape)
        output_states.observe(y, ObservationModel.gaussian(var))

    def update_heteros(
        self,
        output_states: Sequential,
        mu_obs: np.ndarray,
        delta_states: Sequential,
    ):
        """The output holds (mean, noise variance) pairs along its last
        dimension; mu_obs has one value per pair."""
        *rows, num_units = output_states.output_shape
        y = np.reshape(mu_obs, (*rows, num_units // 2))
        output_states.observe(y, ObservationModel.heteroscedastic())

    def update_using_indices(
        self,
        output_states: Sequential,
        mu_obs: np.ndarray,
        var_obs: np.ndarray,
        selected_idx: np.ndarray,
        delta_states: Sequential,
    ):
        """Observes only the output units in selected_idx: the same number
        of 1-based unit ids per row of the output, as from
        Utils.label_to_obs. Every other unit is observed as NaN, so its
        delta is 0, which equals ObservationModel.hrc."""
        shape = output_states.output_shape
        num_units = shape[-1]
        num_rows = int(np.prod(shape[:-1]))
        units = np.reshape(selected_idx, (num_rows, -1)) - 1
        units += num_units * np.arange(num_rows)[:, None]
        y = np.full(num_rows * num_units, np.nan, dtype=np.float32)
        var = np.ones_like(y)
        y[units.ravel()] = mu_obs
        var[units.ravel()] = np.ravel(var_obs)[: units.size]
        output_states.observe(
            y.reshape(shape), ObservationModel.gaussian(var.reshape(shape))
        )
