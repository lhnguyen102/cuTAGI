"""V4 (design sec 9): the FNN of examples/mnist_bench.py, 3 epochs on CUDA,
on both libraries from the same seed and batches. Test accuracies within
0.2%.

The training loop is tagi_trainer of the example without the training
metric. The differences: MNIST is read from the idx files (no torchvision),
net.train() and net.eval() are not called (stealth lacks them; the FNN has
no layer they change), and the forward pass (predict).
"""

import unittest
from test.stealth.devices import requires_cuda, slow
from test.stealth.nets.example_loops import SEED_FUNCTIONS, predict

import numpy as np

import pytagi.nn as legacy_nn
import pytagi.stealth as stealth_nn
from pytagi import HRCSoftmaxMetric, Utils, exponential_scheduler

NUM_EPOCHS = 3
BATCH_SIZE = 128
NUM_CLASSES = 10
INPUT_SIZE = 784
MNIST_FOLDER = "data/mnist"


def mnist(split):
    """split: "train" or "t10k". Flat images normalized as the example's
    torchvision transform, and labels."""
    pixels = np.fromfile(
        f"{MNIST_FOLDER}/{split}-images-idx3-ubyte", dtype=np.uint8, offset=16
    )
    images = ((pixels / 255.0 - 0.1307) / 0.3081).astype(np.float32)
    labels = np.fromfile(
        f"{MNIST_FOLDER}/{split}-labels-idx1-ubyte", dtype=np.uint8, offset=8
    )
    return images.reshape(-1, INPUT_SIZE), labels.astype(np.int32)


def batches(images, labels, rng=None):
    """Flat batches as the example's collate_fn; shuffled if rng is given."""
    order = (
        np.arange(len(labels)) if rng is None else rng.permutation(len(labels))
    )
    for start in range(0, len(labels), BATCH_SIZE):
        idx = order[start : start + BATCH_SIZE]
        yield images[idx].ravel(), labels[idx]


def mnist_fnn_test_error(nn, seed, sigma_v=2.0):
    train_set, test_set = mnist("train"), mnist("t10k")
    rng = np.random.default_rng(seed)
    SEED_FUNCTIONS[nn](seed)
    utils = Utils()
    metric = HRCSoftmaxMetric(num_classes=NUM_CLASSES)
    net = nn.Sequential(
        nn.Linear(INPUT_SIZE, 4096),
        nn.ReLU(),
        nn.Linear(4096, 4096),
        nn.ReLU(),
        nn.Linear(4096, 11),
    )
    net.to_device("cuda")
    out_updater = nn.OutputUpdater(net.device)

    for epoch in range(NUM_EPOCHS):
        sigma_v = exponential_scheduler(
            curr_v=sigma_v, min_v=0.1, decaying_factor=0.99, curr_iter=epoch
        )
        var_y = np.full(
            (BATCH_SIZE * metric.hrc_softmax.num_obs,),
            sigma_v**2,
            dtype=np.float32,
        )
        for x, labels in batches(*train_set, rng):
            predict(net, x, INPUT_SIZE)
            y, y_idx, _ = utils.label_to_obs(
                labels=labels, num_classes=NUM_CLASSES
            )
            out_updater.update_using_indices(
                output_states=net.output_z_buffer,
                mu_obs=y,
                var_obs=var_y,
                selected_idx=y_idx,
                delta_states=net.input_delta_z_buffer,
            )
            net.backward()
            net.step()

    test_error_rates = [
        metric.error_rate(*predict(net, x, INPUT_SIZE), labels)
        for x, labels in batches(*test_set)
    ]
    return sum(test_error_rates) / len(test_error_rates)


@slow
@requires_cuda
class TestV4Mnist(unittest.TestCase):
    def test_v4_mnist_fnn_accuracy_matches_legacy(self):
        legacy = mnist_fnn_test_error(legacy_nn, seed=0)
        new = mnist_fnn_test_error(stealth_nn, seed=0)
        print(f"\nMNIST FNN test error: legacy {legacy:.4%} stealth {new:.4%}")
        self.assertLessEqual(abs(new - legacy), 0.002)
