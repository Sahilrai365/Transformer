#pragma once
#include "matrix.h"
#include <cmath>

class PositionalEncoding {
    public:
    int d_model;
    PositionalEncoding(int d_model);
    Matrix generate(int seq_len);
};