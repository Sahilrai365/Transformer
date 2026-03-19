#include "ffn.h"

FeedForward::FeedForward(int d_model,int hidden_dim)
:linear1(d_model,hidden_dim),
linear2(hidden_dim,d_model){}

Matrix FeedForward::forward(const Matrix& X){
    Matrix out1 = linear1.forward(X);
    Matrix activated = relu.forward(out1);
    Matrix out2 = linear2.forward(activated);
    return out2;
}

Matrix FeedForward::backward(const Matrix& dOut) {

    Matrix dLinear2 = linear2.backward(dOut);
    Matrix dRelu = relu.backward(dLinear2);
    Matrix dLinear1 = linear1.backward(dRelu);

    return dLinear1;
}

void FeedForward::zero_grad() {

    linear1.zero_grad();
    linear2.zero_grad();
}

void FeedForward::step(double lr) {

    linear1.step(lr);
    linear2.step(lr);
}