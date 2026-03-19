#pragma once
#include "linear.h"
#include "relu.h"

class FeedForward {
    public:
    Linear linear1;
    Linear linear2;
    ReLU relu;
    FeedForward(int d_model,int hidden_dim);
    Matrix forward(const Matrix& X);
    Matrix backward(const Matrix& dOut);
    void zero_grad();
    void step(double lr);
};