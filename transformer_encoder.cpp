#include "transformer_encoder.h"

TransformerEncoder::TransformerEncoder(int num_layers,
                                       int d_model,
                                       int num_heads,
                                       int hidden_dim)
    : num_layers(num_layers)
{
    for (int i = 0; i < num_layers; i++) {
        layers.emplace_back(d_model, num_heads, hidden_dim);
    }
}

Matrix TransformerEncoder::forward(const Matrix& X) {

    Matrix out = X;

    for (int i = 0; i < num_layers; i++) {
        out = layers[i].forward(out);
    }

    return out;
}
void TransformerEncoder::zero_grad() {

    for (auto& layer : layers)
        layer.zero_grad();
}

void TransformerEncoder::step(double lr) {

    for (auto& layer : layers)
        layer.step(lr);
}
Matrix TransformerEncoder::backward(const Matrix& dOut) {

    Matrix grad = dOut;

    // Backprop through layers in reverse order
    for (int i = num_layers - 1; i >= 0; i--) {
        grad = layers[i].backward(grad);
    }

    return grad;
}