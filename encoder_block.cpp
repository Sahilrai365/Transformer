#include "encoder_block.h"

EncoderBlock::EncoderBlock(int d_model,
                           int num_heads,
                           int hidden_dim)
    : mha(d_model, num_heads),
      norm1(d_model),
      norm2(d_model),
      ffn(d_model, hidden_dim) {}

Matrix EncoderBlock::forward(const Matrix& X) {

    input_cache = X;

    Matrix attn_out = mha.forward(X);

    add1_cache = X + attn_out;

    norm1_cache = norm1.forward(add1_cache);

    Matrix ffn_out = ffn.forward(norm1_cache);

    add2_cache = norm1_cache + ffn_out;

    Matrix norm_out2 = norm2.forward(add2_cache);

    return norm_out2;
}

Matrix EncoderBlock::backward(const Matrix& dOut) {

    Matrix dAdd2 = norm2.backward(dOut);

    Matrix dNorm1_from_add2 = dAdd2;
    Matrix dFfn             = dAdd2;

    Matrix dNorm1_from_ffn =
        ffn.backward(dFfn);

    Matrix dNorm1 =
        dNorm1_from_add2 + dNorm1_from_ffn;

    Matrix dAdd1 =
        norm1.backward(dNorm1);


    Matrix dX_from_add1 = dAdd1;
    Matrix dAttn        = dAdd1;

// 🔥 Proper attention backward
    Matrix dX_from_attn = mha.backward(dAttn);

    Matrix dX =
        dX_from_add1 + dX_from_attn; 
    

    return dX;
}
void EncoderBlock::zero_grad() {

    mha.zero_grad();
    norm1.zero_grad();
    norm2.zero_grad();
    ffn.zero_grad();
}

void EncoderBlock::step(double lr) {

    mha.step(lr);
    norm1.step(lr);
    norm2.step(lr);
    ffn.step(lr);
}