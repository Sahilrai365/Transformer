#include "matrix.h"
Matrix::Matrix() : rows(0), cols(0) {}
// Constructor
Matrix::Matrix(int r, int c) : rows(r), cols(c) {
    data.resize(r, vector<double>(c, 0.0));
}

// Xavier Initialization
Matrix Matrix::random(int r, int c) {
    Matrix m(r, c);
    random_device rd;
    mt19937 gen(rd());
    double limit = sqrt(6.0 / (r + c));
    uniform_real_distribution<> dis(-limit, limit);

    for (int i = 0; i < r; i++)
        for (int j = 0; j < c; j++)
            m.data[i][j] = dis(gen);

    return m;
}

Matrix Matrix::zeros(int r, int c) {
    return Matrix(r, c);
}

// Transpose
Matrix Matrix::transpose() const {
    Matrix t(cols, rows);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            t.data[j][i] = data[i][j];
    return t;
}

// Addition
Matrix Matrix::operator+(const Matrix& other) const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            result.data[i][j] = data[i][j] + other.data[i][j];
    return result;
}

// Subtraction
Matrix Matrix::operator-(const Matrix& other) const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            result.data[i][j] = data[i][j] - other.data[i][j];
    return result;
}

// Matrix Multiplication
Matrix Matrix::operator*(const Matrix& other) const {
    Matrix result(rows, other.cols);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < other.cols; j++) {
            for (int k = 0; k < cols; k++) {
                result.data[i][j] += data[i][k] * other.data[k][j];
            }
        }
    }
    return result;
}

// Scalar multiply
Matrix Matrix::operator*(double scalar) const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            result.data[i][j] = data[i][j] * scalar;
    return result;
}

// Element-wise multiply
Matrix Matrix::hadamard(const Matrix& other) const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            result.data[i][j] = data[i][j] * other.data[i][j];
    return result;
}

// Get row
vector<double> Matrix::row(int r) const {
    return data[r];
}

// Print
void Matrix::print() const {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++)
            cout << data[i][j] << " ";
        cout << "\n";
    }
}