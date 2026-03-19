#pragma once
#include "matrix.h"
#include<vector>

class Embedding{
    public:
    int vocab_size;
    int d_model;
    Matrix embedding_matrix;
    Embedding(int vocab_size,int d_model);
    Matrix forward(const std::vector<int>& tokens);
};