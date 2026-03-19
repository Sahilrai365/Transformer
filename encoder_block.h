#pragma once
#include "multihead_attention.h"
#include "layernorm.h"
#include "ffn.h"

class EncoderBlock {
    public:
    MultiHeadAttention mha;
    LayerNorm norm1;
    LayerNorm norm2;
    FeedForward ffn;

    Matrix input_cache;
    Matrix add1_cache;
    Matrix norm1_cache;
    Matrix add2_cache;
    EncoderBlock(int d_model,int num_heads,int hidden_dim);
    Matrix forward(const Matrix& X);
    Matrix backward(const Matrix& dOut);
    void zero_grad();
    void step(double lr);
};