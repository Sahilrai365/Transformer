#pragma once
#include "linear.h"
#include "math_utils.h"

class LMHead {
public:
    Linear linear;

    LMHead(int d_model, int vocab_size);

    Matrix forward(const Matrix& X);
    void zero_grad();
    void step(double lr);
    Matrix backward(const Matrix& dY);
};