#include<cmath>
#include<vector>
#include "math_utils.h"
using namespace std;
const double EPS = 1e-9;

double mean(const vector<double>& row){
    double sum = 0.0;
    for(int i = 0;i<row.size();i++){
        sum += row[i];
    }
    return sum/row.size();
}

double variance(const vector<double>& row, double m){
    double sum = 0.0;
    for(int i = 0;i<row.size();i++){
        sum += (row[i]-m)*(row[i]-m);
    }
    return sum/row.size();
}

vector<double> softmax(const vector<double>& v){
    vector<double> result(v.size());
    double max_val = 0;
    for(double x: v){
        if(x> max_val){
            max_val = x;
        }
    }
    double sum = 0.0;
    for(int i = 0;i<v.size();i++){
        result[i] = exp(v[i]-max_val);
        sum +=result[i];
    }
    for(int i = 0;i<v.size();i++){
        result[i] /= (sum + EPS);
    }
    return result;
}
