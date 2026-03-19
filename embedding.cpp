#include "embedding.h"

Embedding::Embedding(int vocab_size, int d_model)
    : vocab_size(vocab_size),
      d_model(d_model),
      embedding_matrix(Matrix::random(vocab_size, d_model)) {}

Matrix Embedding::forward(const std::vector<int>& tokens) {

    int seq_len = tokens.size();
    Matrix output(seq_len, d_model);

    for (int i = 0; i < seq_len; i++) {
        int token_id = tokens[i];

        for (int j = 0; j < d_model; j++) {
            output.data[i][j] =
                embedding_matrix.data[token_id][j];
        }
    }

    return output;
}