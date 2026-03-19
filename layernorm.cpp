#include "layernorm.h"
#include "math_utils.h"
LayerNorm::LayerNorm(int feature_size)
    : features(feature_size),
    gamma(Matrix::random(1,feature_size)),
    beta(Matrix::zeros(1,feature_size)),dgamma(Matrix::zeros(1, feature_size)),
      dbeta(Matrix::zeros(1, feature_size)) {}


Matrix LayerNorm::forward(const Matrix& X){
    input_cache = X;
    x_hat_cache = Matrix(X.rows,X.cols);
    Matrix result(X.rows,X.cols);
    for(int i = 0;i< X.rows;i++){
        vector<double> row = X.row(i);
        double m =mean(row);
        double var = variance(row,m);
        for(int j = 0;j<X.cols;j++){
            double normalized = (X.data[i][j]-m)/sqrt(var+EPS);
            x_hat_cache.data[i][j] = normalized;
            result.data[i][j] = gamma.data[0][j]*normalized+beta.data[0][j];
        }
    }
    return result;
}


Matrix LayerNorm::backward(const Matrix& dY) {

    Matrix dX(dY.rows, dY.cols);

    int N = dY.cols;  // feature dimension

    for (int i = 0; i < dY.rows; i++) {

        double sum_dhat = 0.0;
        double sum_dhat_xhat = 0.0;

        // Step 1: compute dXhat and sums
        vector<double> dXhat(N);

        for (int j = 0; j < N; j++) {

            double dh =
                dY.data[i][j] * gamma.data[0][j];

            dXhat[j] = dh;

            sum_dhat += dh;
            sum_dhat_xhat +=
                dh * x_hat_cache.data[i][j];

            // accumulate dgamma & dbeta
            dgamma.data[0][j] +=
                dY.data[i][j] *
                x_hat_cache.data[i][j];

            dbeta.data[0][j] +=
                dY.data[i][j];
        }

        // recompute variance denominator
        vector<double> row = input_cache.row(i);
        double m = mean(row);
        double var = variance(row, m);
        double denom = sqrt(var + EPS);

        for (int j = 0; j < N; j++) {

            dX.data[i][j] =
                (1.0 / denom) *
                (dXhat[j]
                 - sum_dhat / N
                 - x_hat_cache.data[i][j]
                   * sum_dhat_xhat / N);
        }
    }

    return dX;
}
void LayerNorm::zero_grad() {

    dgamma = Matrix::zeros(1, features);
    dbeta  = Matrix::zeros(1, features);
}

void LayerNorm::step(double lr) {

    gamma = gamma - (dgamma * lr);
    beta  = beta  - (dbeta * lr);
}