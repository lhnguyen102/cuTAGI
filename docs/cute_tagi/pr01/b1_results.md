# B1: legacy profile (V5 speed baselines)

RTX 3090 Ti (sm_86, driver 580.196.07; also drives the desktop display, 21% idle utilization),
CUDA 12.8, nsys 2024.6.2, Release build. legacy code = origin/main 038435c built as C++17;
scripts = benchmarks/stealth/ in the commit that adds this file.

workloads (benchmarks/stealth/b1_legacy_step.py, C4): one train step = forward, label_to_obs,
update_using_indices, backward, step (the examples' step without data loading and
metric.error_rate). B=128, random inputs and labels, 10 warmup + 50 timed steps, device sync
after each step.
```
resnet18   resnet18_cifar10(gain_w=0.1, gain_b=0.1) as in examples/cifar_resnet_bench.py, 3x32x32
mlp        TAGI_FNN of examples/mnist_bench.py: 784-4096-4096-11, ReLU
```
```
bash benchmarks/stealth/b1_legacy_profile.sh       # 30 s idle before each run
python benchmarks/stealth/nsys_summary.py out/b1
```

## ms/iter (plain run, no profiler)

```
workload   run 1 mean   run 2 mean   change   run 2 p90
resnet18   223.78       223.92       +0.1%    225.30
mlp        3.54         3.49         -1.4%    3.57
```
- without the idle wait, a ResNet-18 run started right after the previous ones measured 234.33
  (+4.3%); three runs with 30 s idle: 224.45, 224.32, 224.16 at 2040 MHz, no throttling

## GPU time by kernel group (run 2, nsys run)

kernel groups follow kernel names (nsys_summary.py KERNEL_GROUPS); every number below is from
run 2.

resnet18: nsys run 224.77 ms/iter, GPU busy 222.90 (99.2%); named groups 98.6% of GPU time

| group | ms/iter | % GPU |
|---|---:|---:|
| conv | 195.882 | 87.9 |
| linear | 0.050 | 0.0 |
| BN | 13.125 | 5.9 |
| act | 3.705 | 1.7 |
| pool | 0.041 | 0.0 |
| update | 0.417 | 0.2 |
| memcpy/memset | 6.495 | 2.9 |
| other | 3.189 | 1.4 |

- conv: conv2d_bwd_delta_z_cuda_v2 35.5%, conv2d_bwd_delta_w_cuda_v1 26.0%,
  conv2d_fwd_mean_var_cuda_v3 14.5%, conv2d_bwd_delta_w_cuda_v3 10.7% of GPU time
- memcpy/memset: device-to-device 5.97 ms/iter (140 copies/iter, inside layers); host copies
  0.45 ms/iter
- other: residual add (add_shortcut_*), fill_output_states_on_device

mlp: nsys run 3.64 ms/iter, GPU busy 3.19 (87.6%); named groups 99.7% of GPU time

| group | ms/iter | % GPU |
|---|---:|---:|
| conv | 0.000 | 0.0 |
| linear | 2.500 | 78.4 |
| BN | 0.000 | 0.0 |
| act | 0.027 | 0.9 |
| pool | 0.000 | 0.0 |
| update | 0.550 | 17.2 |
| memcpy/memset | 0.104 | 3.2 |
| other | 0.009 | 0.3 |

- linear: cuBLAS sgemm 39.0%, cutlass::Kernel2 (cuBLAS SIMT sgemm) 15.9%, scale_delta_kernel
  14.9%, square_kernel 6.2% of GPU time
- GPU idle 12.4% of the profiled step: host side, not traced (--trace=cuda only)
