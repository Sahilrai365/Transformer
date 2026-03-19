#include<iostream>
#include<vector>
#include<string>

#include "transformer_encoder.h"
#include "embedding.h"
#include "positional_encoding.h"
#include "lm_head.h"
#include "loss.h"
using namespace std;
int main(){
    string text = "abcabcabcabcabcabc";
    vector<int> tokens;
    for(char c : text){
        if(c == 'a'){
            tokens.push_back(0);
        }
        if(c == 'b'){
            tokens.push_back(1);
        }
        if(c == 'c'){
            tokens.push_back(2);
        }
    }

    int seq_len = 4;
    int vocab_size = 3;
    vector<vector<int>> inputs;
    vector<vector<int>> targets;
    for(int i = 0;i+seq_len <tokens.size();i++){
        vector<int> inp;
        vector<int> tgt;
        for(int j =0;j<seq_len;j++){
            inp.push_back(tokens[i+j]);
            tgt.push_back(tokens[i+j+1]);
        }
        inputs.push_back(inp);
        targets.push_back(tgt);
    }

    int d_model = 16;
    int num_heads = 2;
    int hidden_dim = 32;
    int num_layers =1;

    double lr = 0.001;
    Embedding embedding(vocab_size,d_model);
    PositionalEncoding pe(d_model);
    TransformerEncoder encoder(num_layers,d_model,num_heads,hidden_dim);
    LMHead lm(d_model,vocab_size);
    CrossEntropyLoss criterion;

    for(int epoch = 0;epoch < 500;epoch++){
        double total_loss = 0.0;

        for(int i = 0;i<inputs.size();i++){
            encoder.zero_grad();
            lm.zero_grad();

            Matrix X = embedding.forward(inputs[i]);
            Matrix pos = pe.generate(seq_len);
            Matrix X_with_pos = X+pos;
            Matrix encoded = encoder.forward(X_with_pos);
            Matrix probs = lm.forward(encoded);
            double loss = criterion.forward(probs,targets[i]);
            total_loss += loss;
            Matrix dLogits  =probs;
            for(int k = 0;k<dLogits.rows;k++){
                dLogits.data[k][targets[i][k]] -= 1.0;
            }
            dLogits = dLogits *(1.0/dLogits.rows);
            Matrix dEncoded = lm.backward(dLogits);
            encoder.backward(dEncoded);

            encoder.step(lr);
            lm.step(lr);
        }
    }
    cout << "\nTesting prediction...\n";

    vector<int> test = {0, 1, 2, 0};  // a b c a

    Matrix X = embedding.forward(test);
    Matrix pos = pe.generate(seq_len);
    Matrix encoded = encoder.forward(X + pos);
    Matrix probs = lm.forward(encoded);

    probs.print();

    return 0;
}