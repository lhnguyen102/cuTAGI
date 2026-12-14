"""Time the legacy train step of the B1 workloads (design sec 6).

Run from the repository root:
    python -m benchmarks.stealth.b1_legacy_step --model resnet18 --out_path x.json
The timed steps sit between cudaProfilerStart and cudaProfilerStop, so
`nsys profile --capture-range=cudaProfilerApi` records only those.
"""

import ctypes
import json
import os
import sys
import time

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(os.path.join(REPO_DIR, "build"))

import fire
import numpy as np

from pytagi import HRCSoftmaxMetric, Utils
from pytagi.nn import Linear, OutputUpdater, ReLU, Sequential

cudart = ctypes.CDLL("libcudart.so")
NUM_CLASSES = 10
BATCH_SIZE = 128
WARMUP_STEPS = 10
TIMED_STEPS = 50
SIGMA_V = 1.0


def build_net(model):
    if model == "resnet18":
        from examples.tagi_resnet_model import resnet18_cifar10

        return resnet18_cifar10(gain_w=0.10, gain_b=0.10), 3 * 32 * 32
    if model == "mlp":
        # TAGI_FNN of examples/mnist_bench.py, which needs torchvision to import.
        net = Sequential(
            Linear(784, 4096),
            ReLU(),
            Linear(4096, 4096),
            ReLU(),
            Linear(4096, 11),
        )
        return net, 28 * 28
    raise ValueError(f"unknown model {model!r}: resnet18 | mlp")


def main(model: str, out_path: str):
    net, input_size = build_net(model)
    net.to_device("cuda")
    net.train()
    out_updater = OutputUpdater(net.device)
    utils = Utils()
    metric = HRCSoftmaxMetric(num_classes=NUM_CLASSES)
    var_y = np.full(
        (BATCH_SIZE * metric.hrc_softmax.num_obs,), SIGMA_V**2, dtype=np.float32
    )

    rng = np.random.default_rng(0)
    steps = WARMUP_STEPS + TIMED_STEPS
    inputs = rng.standard_normal((steps, BATCH_SIZE * input_size), np.float32)
    labels = rng.integers(0, NUM_CLASSES, (steps, BATCH_SIZE))

    step_ms = []
    for i in range(steps):
        if i == WARMUP_STEPS:
            cudart.cudaDeviceSynchronize()
            cudart.cudaProfilerStart()
        begin = time.perf_counter()
        net(inputs[i])
        y, y_idx, _ = utils.label_to_obs(
            labels=labels[i], num_classes=NUM_CLASSES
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
        cudart.cudaDeviceSynchronize()
        if i >= WARMUP_STEPS:
            step_ms.append((time.perf_counter() - begin) * 1e3)
    cudart.cudaProfilerStop()

    result = {
        "model": model,
        "batch_size": BATCH_SIZE,
        "iters": TIMED_STEPS,
        "ms_mean": float(np.mean(step_ms)),
        "ms_p90": float(np.percentile(step_ms, 90)),
    }
    with open(out_path, "w") as f:
        json.dump(result, f)
    print(json.dumps(result))


if __name__ == "__main__":
    fire.Fire(main)
