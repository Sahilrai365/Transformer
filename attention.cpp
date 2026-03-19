#include "attention.h"

Matrix Attention::forward(const Matrix& Q,const Matrix& K,const Matrix& V){
    Q_cache =Q;
    K_cache = K;
    V_cache = V;
    int dk = K.cols;

    Matrix scores = Q*K.transpose();
    double scale = 1.0/sqrt(dk);
    scores = scores*scale;
    for(int i =0;i<scores.rows;i++){
        vector<double> row = scores.row(i);
        vector<double> sm = softmax(row);
        for(int j = 0;j<scores.cols;j++){
            scores.data[i][j] = sm[j];
        }
    }
    weights_cache = scores;
    Matrix output = scores*V;
    return output;
}

void Attention::backward(const Matrix& dOut,Matrix& dQ,Matrix& dK,Matrix& dV){
    int dk = K_cache.cols;
    double scale = 1.0/sqrt(dk);
    Matrix dWeights = dOut*V_cache.transpose();
    dV = weights_cache.transpose()*dOut;
    Matrix dScores(dWeights.rows,dWeights.cols);
    for(int i = 0;i<dWeights.rows;i++){
        double row_sum = 0.0;
        for(int j = 0;j<dWeights.cols;j++){
            row_sum +=dWeights.data[i][j]*weights_cache.data[i][j];
        }
        for (int j = 0; j < dWeights.cols; j++) {

            dScores.data[i][j] =
                weights_cache.data[i][j] *
                (dWeights.data[i][j] - row_sum);
        }
    }
    dQ = dScores*K_cache*scale;
    dK = dScores.transpose()*Q_cache*scale;
}