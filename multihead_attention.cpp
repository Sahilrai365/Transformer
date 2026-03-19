#include "multihead_attention.h"
#include <cmath>

MultiHeadAttention::MultiHeadAttention(int d_model,
                                       int num_heads)
    : d_model(d_model),
      num_heads(num_heads),
      head_dim(d_model / num_heads),
      Wq(d_model, d_model),
      Wk(d_model, d_model),
      Wv(d_model, d_model),
      Wo(d_model, d_model) {}


// =========================
// Forward
// =========================
Matrix MultiHeadAttention::forward(const Matrix& X) {

    Q_cache = Wq.forward(X);
    K_cache = Wk.forward(X);
    V_cache = Wv.forward(X);

    int seq_len = X.rows;

    std::vector<Matrix> heads;

    for (int h = 0; h < num_heads; h++) {

        Matrix Qh(seq_len, head_dim);
        Matrix Kh(seq_len, head_dim);
        Matrix Vh(seq_len, head_dim);

        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < head_dim; j++) {

                int col = h * head_dim + j;

                Qh.data[i][j] = Q_cache.data[i][col];
                Kh.data[i][j] = K_cache.data[i][col];
                Vh.data[i][j] = V_cache.data[i][col];
            }
        }

        Matrix head_out =
            attention.forward(Qh, Kh, Vh);

        heads.push_back(head_out);
    }

    concat_cache = Matrix(seq_len, d_model);

    for (int h = 0; h < num_heads; h++) {
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < head_dim; j++) {

                concat_cache.data[i][h * head_dim + j] =
                    heads[h].data[i][j];
            }
        }
    }

    Matrix output = Wo.forward(concat_cache);

    return output;
}


// =========================
// Backward (NO lr here)
// =========================
Matrix MultiHeadAttention::backward(const Matrix& dOut) {

    // 1️⃣ Backprop through Wo
    Matrix dConcat = Wo.backward(dOut);

    int seq_len = dConcat.rows;

    Matrix dQ_total(seq_len, d_model);
    Matrix dK_total(seq_len, d_model);
    Matrix dV_total(seq_len, d_model);

    for (int h = 0; h < num_heads; h++) {

        Matrix dHead(seq_len, head_dim);

        for (int i = 0; i < seq_len; i++)
            for (int j = 0; j < head_dim; j++)
                dHead.data[i][j] =
                    dConcat.data[i][h * head_dim + j];

        Matrix Qh(seq_len, head_dim);
        Matrix Kh(seq_len, head_dim);
        Matrix Vh(seq_len, head_dim);

        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < head_dim; j++) {

                int col = h * head_dim + j;

                Qh.data[i][j] = Q_cache.data[i][col];
                Kh.data[i][j] = K_cache.data[i][col];
                Vh.data[i][j] = V_cache.data[i][col];
            }
        }

        Matrix dQh, dKh, dVh;

        attention.backward(dHead,
                           dQh,
                           dKh,
                           dVh);

        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < head_dim; j++) {

                int col = h * head_dim + j;

                dQ_total.data[i][col] += dQh.data[i][j];
                dK_total.data[i][col] += dKh.data[i][j];
                dV_total.data[i][col] += dVh.data[i][j];
            }
        }
    }

    Matrix dXq = Wq.backward(dQ_total);
    Matrix dXk = Wk.backward(dK_total);
    Matrix dXv = Wv.backward(dV_total);

    Matrix dX = dXq + dXk + dXv;

    return dX;
}


// =========================
// Gradient Utilities
// =========================
void MultiHeadAttention::zero_grad() {

    Wq.zero_grad();
    Wk.zero_grad();
    Wv.zero_grad();
    Wo.zero_grad();
}

void MultiHeadAttention::step(double lr) {

    Wq.step(lr);
    Wk.step(lr);
    Wv.step(lr);
    Wo.step(lr);
}