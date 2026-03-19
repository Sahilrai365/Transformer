#pragma once
#include <vector>
#include <cmath>

extern const double EPS;
double mean(const std::vector<double>& v);
double variance(const std::vector<double>& v, double m);
std::vector<double> softmax(const std::vector<double>& v);