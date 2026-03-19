#include "lm_head.h"

LMHead::LMHead(int d_model, int vocab_size)
    : linear(d_model, vocab_size) {}

Matrix LMHead::forward(const Matrix& X) {

    Matrix logits = linear.forward(X);

    // Apply row-wise softmax
    for (int i = 0; i < logits.rows; i++) {
        vector<double> row = logits.row(i);
        vector<double> sm = softmax(row);

        for (int j = 0; j < logits.cols; j++) {
            logits.data[i][j] = sm[j];
        }
    }

    return logits;
}
void LMHead::zero_grad() {
    linear.zero_grad();
}

void LMHead::step(double lr) {
    linear.step(lr);
}
Matrix LMHead::backward(const Matrix& dY){
    return linear.backward(dY);
}