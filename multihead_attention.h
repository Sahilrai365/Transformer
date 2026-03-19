#pragma once
#include "matrix.h"
#include "linear.h"
#include "attention.h"
#include <vector>

class MultiHeadAttention{
    public:
    int d_model;
    int num_heads;
    int head_dim;

    Linear Wq;
    Linear Wk;
    Linear Wv;
    Linear Wo;
    Attention attention;
    Matrix Q_cache;
    Matrix K_cache;
    Matrix V_cache;
    Matrix concat_cache;
    MultiHeadAttention(int d_model,int num_heads);
    Matrix forward(const Matrix& X);
    Matrix backward(const Matrix& dOut);
    void zero_grad();
    void step(double lr);
};