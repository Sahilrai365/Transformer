#pragma once
#include<iostream>
#include<cmath>
#include<vector>
#include<random>
using namespace std;
class Matrix {
    public:
    int rows;
    int cols;
    vector<vector<double>> data;
    Matrix();
    Matrix (int r,int c);
    static Matrix random(int r,int c);
    static Matrix zeros(int r,int c);

    Matrix transpose() const;
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;
    Matrix operator*(double scaler) const;
    Matrix hadamard(const Matrix& other) const;
    vector<double> row(int r) const;
    void print() const;
};