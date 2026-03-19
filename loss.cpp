#include "loss.h"

double CrossEntropyLoss::forward(const Matrix& probs,
                                 const std::vector<int>& targets) {

    double loss = 0.0;

    for (int i = 0; i < probs.rows; i++) {

        int target = targets[i];

        double p = probs.data[i][target];

        loss += -log(p + 1e-9);  // stability
    }

    return loss / probs.rows;
}