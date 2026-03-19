#pragma once
#include "encoder_block.h"
#include <vector>

class TransformerEncoder{
    public:
    int num_layers;
    std::vector<EncoderBlock> layers;

    TransformerEncoder(int num_layers,int d_model,int num_heads,int hidden_dim);
    Matrix forward(const Matrix& X);
    void zero_grad();
    void step(double lr);
    Matrix backward(const Matrix& dY);
};