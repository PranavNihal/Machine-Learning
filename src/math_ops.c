
#include <stdio.h>
#include <stdlib.h>
#include "matrix.h"

float *create_matrix(int rows, int cols)
{
    if (rows <= 0 || cols <= 0)
    {
        return NULL;
    }
    float *matrix = calloc((cols * rows), sizeof(float));
    if (matrix == NULL)
    {
        return NULL;
    }
    return matrix;
}

void free_matrix(float *matrix)
{
    if (matrix == NULL)
    {
        return;
    }
    free(matrix);
}

float *matrix_scalar(const float *array, int rows, int cols, float scalar)
{
    if (array == NULL || rows <= 0 || cols <= 0)
    {
        return NULL;
    }

    float *scalartmatrix = create_matrix(rows, cols);
    if (scalartmatrix == NULL)
    {
        return NULL;
    }
    for (int i = 0; i < (rows * cols); i++)
    {
        scalartmatrix[i] = array[i] * scalar;
    }
    return scalartmatrix;
}

float *matrix_add(const float *A, int rows_A, int cols_A, const float *B, int rows_B, int cols_B)
{
    if (A == NULL || B == NULL || rows_A != rows_B || cols_A != cols_B)
    {
        return NULL;
    }

    int size = rows_A * cols_A;
    float *result = create_matrix(rows_A, cols_A);
    if (result == NULL)
    {
        return NULL;
    }
    for (int i = 0; i < size; i++)
    {
        result[i] = A[i] + B[i];
    }
    return result;
}

float *matrix_sub(const float *A, int rows_A, int cols_A, const float *B, int rows_B, int cols_B)
{
    if (A == NULL || B == NULL || rows_A != rows_B || cols_A != cols_B)
    {
        return NULL;
    }

    int size = rows_A * cols_A;
    float *result = create_matrix(rows_A, cols_A);
    if (result == NULL)
    {
        return NULL;
    }
    for (int i = 0; i < size; i++)
    {
        result[i] = A[i] - B[i];
    }
    return result;
}

float *matrix_transpose(const float *Array, int rows, int cols)
{
    if (Array == NULL || rows <= 0 || cols <= 0)
    {
        return NULL;
    }
    float *transpose = create_matrix(cols, rows);
    if (transpose == NULL)
    {
        return NULL;
    }
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            transpose[j * rows + i] = Array[i * cols + j];
        }
    }
    return transpose;
}
float *matrix_multiply(const float *A, int rows_A, int cols_A, const float *B, int rows_B, int cols_B)
{
    if (cols_A != rows_B || A == NULL || B == NULL)
    {
        return NULL;
    }
    float *result = create_matrix(rows_A, cols_B);
    if (result == NULL)
    {
        return NULL;
    }
    for (int i = 0; i < rows_A; i++)
    {
        for (int j = 0; j < cols_B; j++)
        {
            int index_res = (i * cols_B) + j;
            result[index_res] = 0.0f;
            for (int k = 0; k < cols_A; k++)
            {
                int index1 = (i * cols_A) + k;
                int index2 = (k * cols_B) + j;
                result[index_res] += A[index1] * B[index2];
            }
        }
    }
    return result;
}

float *matrix_bias(const float *M, int rows, int cols, const float *B)
{
    if (rows <= 0 || cols <= 0 || M == NULL || B == NULL)
    {
        return NULL;
    }
    float *bias = create_matrix(rows, cols);
    if (bias == NULL)
    {
        return NULL;
    }
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            int index = i * cols + j;
            bias[index] = M[index] + B[j];
        }
    }
    return bias;
}