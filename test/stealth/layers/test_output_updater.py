import unittest
from test.stealth.devices import requires_cuda
from test.stealth.layers.test_observation import (
    SHAPE,
    legacy_gaussian,
    legacy_heteroscedastic,
    legacy_hrc,
    output_delta,
    random_output,
)
from test.stealth.tolerance import assert_obs_delta_close

import numpy as np

from pytagi import Utils
from pytagi.stealth import OutputUpdater


def shim_delta(device, out, update):
    """The output delta that update(updater, net) writes, called as legacy
    scripts call it: flat arrays and the net's buffer properties."""
    return output_delta(
        device, out, lambda net: update(OutputUpdater(net.device), net)
    )


class OutputUpdaterTests:
    device: str

    def test_update_matches_legacy_with_a_longer_var_obs(self):
        """Legacy scripts pass var_obs of a full batch for the last, smaller
        batch; legacy reads only its first y.size values."""
        rng = np.random.default_rng(0)
        out = random_output(rng)
        y = rng.normal(size=SHAPE).astype(np.float32)
        var_obs = rng.uniform(0.01, 1.0, 2 * y.size).astype(np.float32)

        new = shim_delta(
            self.device,
            out,
            lambda updater, net: updater.update(
                output_states=net.output_z_buffer,
                mu_obs=y.ravel(),
                var_obs=var_obs,
                delta_states=net.input_delta_z_buffer,
            ),
        )

        legacy = legacy_gaussian(out, y, var_obs[: y.size].reshape(SHAPE))
        assert_obs_delta_close(new, legacy)

    def test_update_heteros_matches_legacy(self):
        rng = np.random.default_rng(1)
        out = random_output(rng, (SHAPE[0], 2 * SHAPE[1]))
        out.mu[:, 1::2] = rng.uniform(0.05, 2.0, size=SHAPE)
        y = rng.normal(size=SHAPE).astype(np.float32)

        new = shim_delta(
            self.device,
            out,
            lambda updater, net: updater.update_heteros(
                output_states=net.output_z_buffer,
                mu_obs=y.ravel(),
                delta_states=net.input_delta_z_buffer,
            ),
        )

        assert_obs_delta_close(new, legacy_heteroscedastic(out, y))

    def test_update_using_indices_matches_legacy(self):
        rng = np.random.default_rng(2)
        for num_classes, num_tokens in [(10, 7), (50267, 4)]:
            with self.subTest(num_classes=num_classes):
                utils = Utils()
                num_units = utils.get_hierarchical_softmax(num_classes).len
                out = random_output(rng, (num_tokens, num_units))
                labels = rng.integers(0, num_classes, num_tokens)
                y, path_units, num_levels = utils.label_to_obs(
                    labels.astype(np.int32), num_classes
                )
                var_obs = rng.uniform(0.01, 1.0, (num_tokens + 2) * num_levels)
                var_obs = var_obs.astype(np.float32)

                new = shim_delta(
                    self.device,
                    out,
                    lambda updater, net: updater.update_using_indices(
                        output_states=net.output_z_buffer,
                        mu_obs=y,
                        var_obs=var_obs,
                        selected_idx=path_units,
                        delta_states=net.input_delta_z_buffer,
                    ),
                )

                legacy = legacy_hrc(out, num_classes, labels, var_obs[: y.size])
                assert_obs_delta_close(new, legacy)


class TestOutputUpdaterCpu(OutputUpdaterTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestOutputUpdaterCuda(OutputUpdaterTests, unittest.TestCase):
    device = "cuda"
