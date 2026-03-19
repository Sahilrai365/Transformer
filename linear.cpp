#include "linear.h"

Linear::Linear(int in_f,int out_f)
    :in_features(in_f),
    out_features(out_f),
    W(Matrix::random(in_f,out_f)),
    b(Matrix::zeros(1,out_f)),
    dW(Matrix::zeros(in_f, out_f)),
    db(Matrix::zeros(1, out_f)){}
    

    
Matrix Linear::forward(const Matrix& X){
    input_cache = X;
    Matrix Y = X*W;
    for(int i = 0;i<Y.rows;i++){
        for(int j =0;j<Y.cols;j++){
            Y.data[i][j] += b.data[0][j];
        }
    }
    return Y;
}
Matrix Linear::backward(const Matrix& dY){
    dW = input_cache.transpose()*dY;
    for(int j =0;j<dY.cols;j++){
        double sum = 0.0;
        for(int i =0 ;i<dY.rows;i++){
            sum += dY.data[i][j];
        }
        db.data[0][j] = sum;
    }
    Matrix dX = dY*W.transpose();
    return dX;
}

void Linear::zero_grad() {

    dW = Matrix::zeros(in_features, out_features);
    db = Matrix::zeros(1, out_features);
}

void Linear::step(double lr) {

    W = W - (dW * lr);
    b = b - (db * lr);
}