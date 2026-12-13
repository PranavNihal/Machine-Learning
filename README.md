# C-Neural-Network-Engine

A lightweight, modular, zero-dependency neural network engine written purely in C11. Built from first principles, this project implements flat 1D row-major tensor operations, He-uniform parameter initialization, multi-layer forward/backward propagation, numerically stable activations, and first-order SGD optimization without external BLAS or linear algebra libraries.

[Benchmark Report (PDF)](docs/benchmark_report.pdf)

[Benchmarking Report - Hashnode] (https://ciel.hashnode.dev/benchmarking-a-zero-dependency-c11-neural-network-engine-against-pytorch)

## Benchmark Highlights

The included CPU benchmarks cover dense-layer throughput, elementwise kernels, numerical parity, and end-to-end MLP training. On the Intel Core Ultra 9 185H testbed, the C11 engine measured 24.990 ms per training step for a 784 → 256 → 128 → 10 MLP (batch 64); PyTorch measured 1.048 ms with one thread and 1.005 ms with default threading. Dense GEMMs account for about 97% of the C step time. Optimized contiguous SGD updates reached 87.96 GB/s effective bandwidth. See the report for methodology, testbed details, and full results.

---

## Engine Architecture

The codebase separates low-level linear algebra routines, layer execution mechanics, non-linear activations, objective functions, gradient updates, and reproducible benchmark harnesses:

```text
.
├── include/
│   └── matrix.h           # Central API header & DenseLayer data structure
├── src/
│   ├── activation.c       # Forward/backward activations (ReLU, Sigmoid, Max-Subtracted Softmax)
│   ├── dense.c            # Fully-connected layer forward/backward passes & He-uniform init
│   ├── loss.c             # Loss metrics & fused gradients (MSE, Cross-Entropy)
│   ├── math_ops.c         # Flat 1D array linear algebra & heap matrix management
│   └── sgd.c              # Stochastic Gradient Descent parameter update routines
├── benchmarks/
│   ├── bench_kernels.c    # High-resolution microbenchmarks (GFLOPS & memory bandwidth)
│   ├── bench_e2e.c        # End-to-end MLP training step latency & throughput benchmark
│   └── bench_pytorch.py   # Single-threaded and multi-threaded PyTorch baseline comparison
├── main.c                 # Driver program & smoke test
├── LICENSE
└── README.md
