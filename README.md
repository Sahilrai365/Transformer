# Transformer from Scratch in C++

This project is a minimalistic implementation of a Transformer encoder built from the ground up in C++ for educational purposes. It demonstrates the core components of the Transformer architecture without relying on external deep learning frameworks.

## Features

- **Custom Matrix Library**: Includes a lightweight matrix library implemented in `matrix.h` and `matrix.cpp` for essential linear algebra operations.
- **Multi-Head Attention**: Implements the scaled dot-product attention mechanism.
- **Positional Encoding**: generated sinusoidal positional encodings.
- **Layer Normalization**: Adds stability to the training process.
- **Feed-Forward Networks**: Standard position-wise feed-forward networks.
- **End-to-End Example**: Includes a training loop on a simple synthetic dataset and an inference step.

## Getting Started

### Prerequisites

- A C++ compiler (e.g., `g++`) supporting C++11 or later.

### Compilation

You can compile the project using `g++` by running the following command in the project directory:

```bash
g++ *.cpp -o transformer
```

### Running the Project

After compilation, run the executable:

On Windows:
```bash
transformer.exe
```

On Linux/macOS:
```bash
./transformer
```

### Expected Output

The program will start training a small Transformer model on a dummy dataset (`abcabc...`). You will see the training loss decrease over epochs, followed by a test prediction.

```
Epoch: 0 Loss: ...
...
Epoch: 499 Loss: ...

Testing prediction...
[Prediction Probabilities Matrix]
```

## detailed Structure

- `main.cpp`: Entry point containing the training loop and inference example.
- `transformer_encoder.h/cpp`: The main Transformer Encoder class.
- `encoder_block.h/cpp`: Single encoder layer implementation.
- `multihead_attention.h/cpp`: Multi-head attention mechanism.
- `positional_encoding.h/cpp`: Generates positional embeddings.
- `embedding.h/cpp`: Token embedding layer.
- `lm_head.h/cpp`: Language modeling head (linear layer projecting to vocabulary size).
- `matrix.h/cpp`: Custom matrix operations library.
- `loss.h/cpp`: Cross-entropy loss implementation.
- `attention.h/cpp`, `ffn.h/cpp`, `layernorm.h/cpp`, `relu.h/cpp`: Other modular components.

## License

This project is open-source and available under the MIT License.
