#ifndef MATRIX_H
#define MATRIX_H

typedef struct
{
    int in_features;
    int out_features;

    float *weights;
    float *biases;

    float *dW;
    float *dB;

} DenseLayer;

DenseLayer *dense_layer_create(int in_features, int out_features);
void dense_layer_free(DenseLayer *layer);
void weight_init(DenseLayer *layer);
void forward_pass(DenseLayer *layer, const float *X, float *out, int M);
int backward(const float *X, const float *W, const float *d_out, float *dW, float *dB, float *dX, int M, int K, int N);
int dense_layer_backward(DenseLayer *layer, const float *X, const float *d_out, float *dX, int M);

void relu_forward(const float *in, float *out, int size);
void relu_backward(const float *in, const float *d_out, float *d_in, int size);
void sigmoid_forward(const float *in, float *out, int size);
int sigmoid_derivative(const float *sigmoid_out, const float *d_out, float *d_in, int size);
void softmax_forward(const float *in, float *out, int rows, int cols);
int softmax_derivative(const float *softmax_out, const float *d_out, float *d_in, int size);

float MSE_Loss(const float *predictions, const float *targets, int size);
void mse_der(const float *predictions, const float *targets, float *d_out, int size);
float cross_entropy_loss(const float *y_pred, const float *y_true, float *d_out, int num_samples, int num_classes);

void sgd(float *params, const float *grads, float lr, int size, int M);
void sgd_update_layer(DenseLayer *layer, float lr, int M);

float *create_matrix(int rows, int cols);
void free_matrix(float *matrix);
float *matrix_add(const float *A, int rows_A, int cols_A, const float *B, int rows_B, int cols_B);
float *matrix_sub(const float *A, int rows_A, int cols_A, const float *B, int rows_B, int cols_B);
float *matrix_scalar(const float *array, int rows, int cols, float scalar);
float *matrix_transpose(const float *Array, int rows, int cols);
float *matrix_multiply(const float *A, int rows_A, int cols_A, const float *B, int rows_B, int cols_B);
float *matrix_bias(const float *M, int rows, int cols, const float *B);

#endif