#include "relu.h"
Matrix ReLU::forward(const Matrix& X){
    input_cache = X;
    Matrix result(X.rows,X.cols);
    for(int i = 0;i<X.rows;i++){
        for(int j = 0;j<X.cols;j++){
            result.data[i][j] = (X.data[i][j]>0) ? X.data[i][j]:0;
        }
    }
    return result;
}

Matrix ReLU::backward(const Matrix& dY) {

    Matrix dX(dY.rows, dY.cols);

    for (int i = 0; i < dY.rows; i++) {
        for (int j = 0; j < dY.cols; j++) {

            if (input_cache.data[i][j] > 0)
                dX.data[i][j] = dY.data[i][j];
            else
                dX.data[i][j] = 0.0;
        }
    }

    return dX;
}