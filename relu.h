#pragma once
#include "matrix.h"

class ReLU {
public:
Matrix input_cache;
Matrix forward(const Matrix& X);
Matrix backward(const Matrix& dY);
};