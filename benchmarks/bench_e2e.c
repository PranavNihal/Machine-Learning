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

int main(void)
{
    const int M = 64;
    const int IN_DIM = 784, H1 = 256, H2 = 128, OUT_DIM = 10;
    const int WARMUP = 50;
    const int STEPS = 1000;
    const float lr = 0.01f;

    DenseLayer *fc1 = dense_layer_create(IN_DIM, H1);
    DenseLayer *fc2 = dense_layer_create(H1, H2);
    DenseLayer *fc3 = dense_layer_create(H2, OUT_DIM);
    weight_init(fc1);
    weight_init(fc2);
    weight_init(fc3);

    float *X = create_matrix(M, IN_DIM);
    float *Y = create_matrix(M, OUT_DIM);

    float *z1 = create_matrix(M, H1);
    float *a1 = create_matrix(M, H1);
    float *z2 = create_matrix(M, H2);
    float *a2 = create_matrix(M, H2);
    float *z3 = create_matrix(M, OUT_DIM);
    float *probs = create_matrix(M, OUT_DIM);

    float *dz3 = create_matrix(M, OUT_DIM);
    float *da2 = create_matrix(M, H2);
    float *dz2 = create_matrix(M, H2);
    float *da1 = create_matrix(M, H1);
    float *dz1 = create_matrix(M, H1);
    float *dX = create_matrix(M, IN_DIM);

    for (int i = 0; i < M * IN_DIM; i++) X[i] = 0.01f * (float)(i % 100);
    for (int i = 0; i < M; i++) Y[i * OUT_DIM + (i % OUT_DIM)] = 1.0f;

    double *step_times = malloc(STEPS * sizeof(double));
    volatile float sink_loss = 0.0f; // Prevent dead-code elimination

    for (int step = 0; step < WARMUP + STEPS; step++)
    {
        double t0 = now_sec();

        // Forward
        forward_pass(fc1, X, z1, M);
        relu_forward(z1, a1, M * H1);
        forward_pass(fc2, a1, z2, M);
        relu_forward(z2, a2, M * H2);
        forward_pass(fc3, a2, z3, M);
        softmax_forward(z3, probs, M, OUT_DIM);
        float loss = cross_entropy_loss(probs, Y, dz3, M, OUT_DIM);

        // Backward
        dense_layer_backward(fc3, a2, dz3, da2, M);
        relu_backward(z2, da2, dz2, M * H2);
        dense_layer_backward(fc2, a1, dz2, da1, M);
        relu_backward(z1, da1, dz1, M * H1);
        dense_layer_backward(fc1, X, dz1, dX, M);

        // Update
        sgd_update_layer(fc1, lr, M);
        sgd_update_layer(fc2, lr, M);
        sgd_update_layer(fc3, lr, M);

        double dt = now_sec() - t0;
        sink_loss = loss;
        if (step >= WARMUP)
        {
            step_times[step - WARMUP] = dt;
        }
    }

    double total_sec = 0.0;
    for (int i = 0; i < STEPS; i++) total_sec += step_times[i];

    qsort(step_times, STEPS, sizeof(double), cmp_double);
    double median_ms = step_times[STEPS / 2] * 1000.0;
    double p95_ms = step_times[(int)(STEPS * 0.95)] * 1000.0;
    double samples_per_sec = ((double)M * STEPS) / total_sec;

    printf("=== END-TO-END C BENCHMARK (784->256->128->10, Batch=%d, Steps=%d) ===\n", M, STEPS);
    printf("Final loss (sink): %.6f\n", sink_loss);
    printf("Total time:        %.3f s\n", total_sec);
    printf("Median step time:  %.3f ms\n", median_ms);
    printf("P95 step time:     %.3f ms\n", p95_ms);
    printf("Throughput:        %.0f samples/sec\n", samples_per_sec);

    free(step_times);
    dense_layer_free(fc1); dense_layer_free(fc2); dense_layer_free(fc3);
    free_matrix(X); free_matrix(Y);
    free_matrix(z1); free_matrix(a1); free_matrix(z2); free_matrix(a2);
    free_matrix(z3); free_matrix(probs);
    free_matrix(dz3); free_matrix(da2); free_matrix(dz2);
    free_matrix(da1); free_matrix(dz1); free_matrix(dX);
    return 0;
}