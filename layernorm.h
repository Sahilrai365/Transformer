#pragma once
#include "matrix.h"
#include "math_utils.h"
#include<vector>
class LayerNorm {
    public:
    int features;
    Matrix gamma;
    Matrix beta;
    Matrix input_cache;
    Matrix x_hat_cache;
    Matrix dgamma;
    Matrix dbeta;

    LayerNorm(int feature_size);
    Matrix forward(const Matrix& x);
    Matrix backward(const Matrix& dY);
    void zero_grad();
    void step(double lr);
};