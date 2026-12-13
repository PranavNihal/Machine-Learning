import time
import numpy as np
import torch
import torch.nn as nn

def run_bench(num_threads):
    torch.set_num_threads(num_threads)
    M = 64
    WARMUP = 50
    STEPS = 1000

    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    X = torch.randn(M, 784)
    Y = torch.randint(0, 10, (M,))

    step_times = []
    for step in range(WARMUP + STEPS):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model(X)
        loss = criterion(out, Y)
        loss.backward()
        optimizer.step()
        dt = time.perf_counter() - t0
        if step >= WARMUP:
            step_times.append(dt)

    step_times = np.array(step_times)
    total_sec = np.sum(step_times)
    median_ms = np.median(step_times) * 1000.0
    p95_ms = np.percentile(step_times, 95) * 1000.0
    samples_per_sec = (M * STEPS) / total_sec

    print(f"=== PYTORCH BENCHMARK (threads={num_threads}, Batch={M}, Steps={STEPS}) ===")
    print(f"Total time:        {total_sec:.3f} s")
    print(f"Median step time:  {median_ms:.3f} ms")
    print(f"P95 step time:     {p95_ms:.3f} ms")
    print(f"Throughput:        {samples_per_sec:.0f} samples/sec\n")

if __name__ == "__main__":
    run_bench(1)
    run_bench(torch.get_num_threads())