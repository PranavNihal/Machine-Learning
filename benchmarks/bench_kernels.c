#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include "matrix.h"

static double now_sec(void)
{
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init)
    {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_time(double *times, int n)
{
    qsort(times, n, sizeof(double), cmp_double);
    return (n % 2 == 0) ? 0.5 * (times[n / 2 - 1] + times[n / 2]) : times[n / 2];
}

static void bench_dense(int M, int K, int N, int warmup, int runs)
{
    DenseLayer *layer = dense_layer_create(K, N);
    weight_init(layer);

    float *X = create_matrix(M, K);
    float *out = create_matrix(M, N);
    float *d_out = create_matrix(M, N);
    float *dX = create_matrix(M, K);

    for (int i = 0; i < M * K; i++)
        X[i] = 0.01f * (float)(i % 100);
    for (int i = 0; i < M * N; i++)
        d_out[i] = 0.01f * (float)(i % 100);

    double *t_fwd = malloc(runs * sizeof(double));
    double *t_bwd = malloc(runs * sizeof(double));

    // Warmup
    for (int w = 0; w < warmup; w++)
    {
        forward_pass(layer, X, out, M);
        dense_layer_backward(layer, X, d_out, dX, M);
    }

    // Timed runs
    for (int r = 0; r < runs; r++)
    {
        double t0 = now_sec();
        forward_pass(layer, X, out, M);
        t_fwd[r] = now_sec() - t0;

        double t1 = now_sec();
        dense_layer_backward(layer, X, d_out, dX, M);
        t_bwd[r] = now_sec() - t1;
    }

    double med_fwd = median_time(t_fwd, runs);
    double med_bwd = median_time(t_bwd, runs);

    // Forward: 2*M*K*N FLOPs | Backward: dW (2*M*K*N) + dX (2*M*K*N) = 4*M*K*N FLOPs
    double gflops_fwd = (2.0 * (double)M * K * N) / (med_fwd * 1e9);
    double gflops_bwd = (4.0 * (double)M * K * N) / (med_bwd * 1e9);

    printf("| %4d x %4d x %4d | %8.3f ms (%6.2f GFLOPS) | %8.3f ms (%6.2f GFLOPS) |\n",
           M, K, N, med_fwd * 1000.0, gflops_fwd, med_bwd * 1000.0, gflops_bwd);

    free(t_fwd);
    free(t_bwd);
    dense_layer_free(layer);
    free_matrix(X);
    free_matrix(out);
    free_matrix(d_out);
    free_matrix(dX);
}

static void bench_elementwise(int warmup, int runs)
{
    const int ROWS = 1024;
    const int COLS = 1024;
    const int SIZE = ROWS * COLS; // 1,048,576 floats (~4.0 MB per buffer)

    float *in = create_matrix(ROWS, COLS);
    float *out = create_matrix(ROWS, COLS);
    float *grad = create_matrix(ROWS, COLS);

    for (int i = 0; i < SIZE; i++)
    {
        in[i] = ((float)(i % 200) - 100.0f) * 0.05f;
        grad[i] = 0.001f;
    }

    double *times = malloc(runs * sizeof(double));
    double bytes_rw2 = 2.0 * (double)SIZE * sizeof(float); // 1 read + 1 write
    double bytes_rw3 = 3.0 * (double)SIZE * sizeof(float); // 2 reads + 1 write (SGD)

    // 1. ReLU Forward
    for (int w = 0; w < warmup; w++)
        relu_forward(in, out, SIZE);
    for (int r = 0; r < runs; r++)
    {
        double t0 = now_sec();
        relu_forward(in, out, SIZE);
        times[r] = now_sec() - t0;
    }
    double med = median_time(times, runs);
    printf("| %-18s | %8.3f ms | %6.2f GB/s |\n", "relu_forward", med * 1000.0, bytes_rw2 / (med * 1e9));

    // 2. Sigmoid Forward
    for (int w = 0; w < warmup; w++)
        sigmoid_forward(in, out, SIZE);
    for (int r = 0; r < runs; r++)
    {
        double t0 = now_sec();
        sigmoid_forward(in, out, SIZE);
        times[r] = now_sec() - t0;
    }
    med = median_time(times, runs);
    printf("| %-18s | %8.3f ms | %6.2f GB/s |\n", "sigmoid_forward", med * 1000.0, bytes_rw2 / (med * 1e9));

    // 3. Softmax Forward (1024 rows x 1024 classes)
    for (int w = 0; w < warmup; w++)
        softmax_forward(in, out, ROWS, COLS);
    for (int r = 0; r < runs; r++)
    {
        double t0 = now_sec();
        softmax_forward(in, out, ROWS, COLS);
        times[r] = now_sec() - t0;
    }
    med = median_time(times, runs);
    printf("| %-18s | %8.3f ms | %6.2f GB/s |\n", "softmax_forward", med * 1000.0, bytes_rw2 / (med * 1e9));

    // 4. SGD Update (in-place read params + read grads + write params)
    for (int w = 0; w < warmup; w++)
        sgd(in, grad, 0.01f, SIZE, 64);
    for (int r = 0; r < runs; r++)
    {
        double t0 = now_sec();
        sgd(in, grad, 0.01f, SIZE, 64);
        times[r] = now_sec() - t0;
    }
    med = median_time(times, runs);
    printf("| %-18s | %8.3f ms | %6.2f GB/s |\n", "sgd_update", med * 1000.0, bytes_rw3 / (med * 1e9));

    free(times);
    free_matrix(in);
    free_matrix(out);
    free_matrix(grad);
}

int main(void)
{
    printf("=== COMPUTE-BOUND: DENSE LAYER (M x K x N) ===\n");
    printf("| Shape (M x K x N)  | Forward Pass               | Backward Pass (dW + dX)    |\n");
    printf("|--------------------|----------------------------|----------------------------|\n");
    bench_dense(64, 64, 64, 10, 100);
    bench_dense(64, 256, 128, 10, 100);
    bench_dense(64, 784, 256, 10, 50);
    bench_dense(512, 512, 512, 5, 30);
    bench_dense(1024, 1024, 1024, 3, 15);

    printf("\n=== MEMORY-BOUND: ELEMENTWISE & OPTIMIZER (1M floats / 4 MB) ===\n");
    printf("| Kernel             | Median Time | Effective BW |\n");
    printf("|--------------------|-------------|--------------|\n");
    bench_elementwise(10, 50);

    return 0;
}