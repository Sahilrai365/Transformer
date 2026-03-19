#pragma once
#include "matrix.h"
#include<vector>
#include<cmath>

class CrossEntropyLoss{
    public:
    double forward(const Matrix& probs,
    const std::vector<int>& targets);
};