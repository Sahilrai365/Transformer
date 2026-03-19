#pragma once
#include "matrix.h"
class Linear{
    public:
    int in_features;
    int out_features;
    Matrix W;
    Matrix b;
    Matrix input_cache;
    Matrix dW;
    Matrix db;
    Linear(int in_f,int out_f);
    void zero_grad();
    void step(double lr);
    Matrix forward(const Matrix& X);
    Matrix backward(const Matrix& dY);
};