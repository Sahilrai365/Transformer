#include "positional_encoding.h"

PositionalEncoding::PositionalEncoding(int d_model):
d_model(d_model){}

Matrix PositionalEncoding::generate(int seq_len){
    Matrix pe(seq_len,d_model);
    for(int pos = 0;pos<seq_len;pos++){
        for(int i = 0;i<d_model;i++){
            double angle = pos/pow(10000.0,(2.0*(i/2))/d_model);
            if(i%2 == 0){
                pe.data[pos][i] = sin(angle);
            }
            else{
                pe.data[pos][i] = cos(angle);
            }
        }
    }
    return pe;
}