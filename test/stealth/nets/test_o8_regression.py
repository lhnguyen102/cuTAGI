"""O8 (design sec 9): examples/regression.py and regression_heteros.py on
both libraries. The stealth mean of test RMSE and log-likelihood over 5 seeds
lies inside the legacy min-max band over the same seeds. Not each stealth
seed: one seed matches legacy to 6e-8 relative (regression), so the seeds at
the ends of the band sit on its edge; regression_heteros parts from legacy
after 20 epochs, as legacy CPU and CUDA do (pr05/results.md).

The training loops are those of the examples without the plots. The only
line that differs between the libraries is the forward pass (predict).
"""

import unittest
from test.stealth.devices import requires_cuda
from test.stealth.nets.example_loops import SEED_FUNCTIONS, predict

import numpy as np

import pytagi.metric as metric
import pytagi.nn as legacy_nn
import pytagi.stealth as stealth_nn
from examples.data_loader import RegressionDataLoader
from pytagi import Normalizer

SEEDS = range(5)
NUM_EPOCHS = 50
BATCH_SIZE = 10
INPUT_SIZE = 1


def data_loaders(name):
    """name: "1D" or "noise", as in data/toy_example/{x,y}_{train,test}_*."""
    folder = "./data/toy_example"
    train_dtl = RegressionDataLoader(
        x_file=f"{folder}/x_train_{name}.csv",
        y_file=f"{folder}/y_train_{name}.csv",
    )
    test_dtl = RegressionDataLoader(
        x_file=f"{folder}/x_test_{name}.csv",
        y_file=f"{folder}/y_test_{name}.csv",
        x_mean=train_dtl.x_mean,
        x_std=train_dtl.x_std,
        y_mean=train_dtl.y_mean,
        y_std=train_dtl.y_std,
    )
    return train_dtl, test_dtl


def rmse_and_log_lik(train_dtl, mu_preds, std_preds, y_test):
    mu_preds = Normalizer.unstandardize(
        np.array(mu_preds), train_dtl.y_mean, train_dtl.y_std
    )
    std_preds = Normalizer.unstandardize_std(
        np.array(std_preds), train_dtl.y_std
    )
    y_test = Normalizer.unstandardize(
        np.array(y_test), train_dtl.y_mean, train_dtl.y_std
    )
    log_lik = metric.log_likelihood(
        prediction=mu_preds, observation=y_test, std=std_preds
    )
    return metric.rmse(mu_preds, y_test), log_lik


def regression(nn, seed, sigma_v=0.2):
    """examples/regression.py: returns test (RMSE, log-likelihood)."""
    np.random.seed(seed)
    SEED_FUNCTIONS[nn](seed)
    train_dtl, test_dtl = data_loaders("1D")

    net = nn.Sequential(nn.Linear(INPUT_SIZE, 50), nn.ReLU(), nn.Linear(50, 1))
    out_updater = nn.OutputUpdater(net.device)
    var_y = np.full((BATCH_SIZE,), sigma_v**2, dtype=np.float32)

    for _ in range(NUM_EPOCHS):
        for x, y in train_dtl.create_data_loader(BATCH_SIZE):
            predict(net, x, INPUT_SIZE)
            out_updater.update(
                output_states=net.output_z_buffer,
                mu_obs=y,
                var_obs=var_y,
                delta_states=net.input_delta_z_buffer,
            )
            net.backward()
            net.step()

    mu_preds, var_preds, y_test = [], [], []
    for x, y in test_dtl.create_data_loader(BATCH_SIZE, shuffle=False):
        m_pred, v_pred = predict(net, x, INPUT_SIZE)
        mu_preds.extend(m_pred)
        var_preds.extend(v_pred + sigma_v**2)
        y_test.extend(y)
    return rmse_and_log_lik(
        train_dtl, mu_preds, np.array(var_preds) ** 0.5, y_test
    )


def regression_heteros(nn, seed):
    """examples/regression_heteros.py on CUDA: returns test (RMSE,
    log-likelihood)."""
    np.random.seed(seed)
    SEED_FUNCTIONS[nn](seed)
    train_dtl, test_dtl = data_loaders("noise")

    net = nn.Sequential(
        nn.Linear(INPUT_SIZE, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 2),
        nn.EvenExp(),
    )
    net.to_device("cuda")
    out_updater = nn.OutputUpdater(net.device)

    for _ in range(NUM_EPOCHS):
        for x, y in train_dtl.create_data_loader(BATCH_SIZE):
            predict(net, x, INPUT_SIZE)
            out_updater.update_heteros(
                output_states=net.output_z_buffer,
                mu_obs=y,
                delta_states=net.input_delta_z_buffer,
            )
            net.backward()
            net.step()

    mu_preds, var_preds, y_test = [], [], []
    for x, y in test_dtl.create_data_loader(BATCH_SIZE, shuffle=False):
        m_pred, v_pred = predict(net, x, INPUT_SIZE)
        var_preds.extend(v_pred[::2] + m_pred[1::2])
        mu_preds.extend(m_pred[::2])
        y_test.extend(y)
    return rmse_and_log_lik(
        train_dtl, mu_preds, np.array(var_preds) ** 0.5, y_test
    )


class O8Tests:
    def assert_inside_legacy_band(self, run):
        legacy = np.array([run(legacy_nn, seed) for seed in SEEDS])
        new = np.array([run(stealth_nn, seed) for seed in SEEDS])
        low, high = legacy.min(axis=0), legacy.max(axis=0)
        print(f"\n{run.__name__} (RMSE, LL) legacy {legacy.tolist()}")
        print(f"{run.__name__} (RMSE, LL) stealth {new.tolist()}")
        mean = new.mean(axis=0)
        for name, i in [("RMSE", 0), ("log-likelihood", 1)]:
            with self.subTest(metric=name):
                self.assertTrue(
                    low[i] <= mean[i] <= high[i],
                    f"{name}: stealth mean {mean[i]} outside legacy "
                    f"[{low[i]}, {high[i]}]",
                )


class TestO8Regression(O8Tests, unittest.TestCase):
    def test_o8_regression_inside_legacy_band(self):
        self.assert_inside_legacy_band(regression)


@requires_cuda
class TestO8RegressionHeteros(O8Tests, unittest.TestCase):
    def test_o8_regression_heteros_inside_legacy_band(self):
        self.assert_inside_legacy_band(regression_heteros)
