#pragma once
#include "matrix.h"
#include "math_utils.h"

class Attention {
    public:
    Matrix Q_cache;
    Matrix K_cache;
    Matrix V_cache;
    Matrix weights_cache;
    Matrix forward(const Matrix& Q,
    const Matrix& K,
const Matrix& V);
void backward(const Matrix& dOut,Matrix& dQ,
Matrix& dK,
Matrix& dV);
};