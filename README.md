# Neural Network From Scratch

A lightweight, educational neural network framework built entirely from scratch in Python. It implements the fundamental mechanics of neural networks, including forward propagation, backpropagation, gradient descent, activation functions, and loss functions — without relying on machine learning frameworks like TensorFlow or PyTorch.

The goal of this project is to understand how neural networks actually learn by implementing their internal mechanisms manually.

## Features

### 1. Neural Network Architecture
- Sequential model architecture.
- Multiple layers with configurable neuron counts.
- Fully connected (dense) neural network structure.
- Configurable activation function for each layer.
- Multiple output neurons.

### 2. Activation Functions

Supports configurable activation functions:

- Sigmoid
- Tanh
- ReLU
- Leaky ReLU
- Linear
- Softplus
- ELU
- Swish
- GELU

### 3. Loss Functions

Currently implemented:

- Sum of Squared Errors (SSE)
- Mean Squared Error (MSE)
- Binary Cross-Entropy (BCE)

### 4. Optimization

Currently supports:

- **Stochastic Gradient Descent (SGD):** Updates weights after processing each training sample.
- **Batch Gradient Descent:** Accumulates gradients across the training dataset and updates weights after the epoch.

### 5. Learning Mechanisms

- Forward propagation
- Backpropagation
- Gradient calculation for weights and biases
- Gradient accumulation across training samples
- Configurable learning rate
- Automatic weight and bias updates

## How It Works

The network follows the standard neural network training process:

1. **Forward Propagation:** Input data passes through each layer to generate predictions.
2. **Loss Calculation:** The predicted output is compared with the actual output.
3. **Backpropagation:** Gradients are calculated by propagating errors backward through the network.
4. **Gradient Accumulation:** Weight and bias gradients are stored for optimization.
5. **Weight Updates:** The optimizer updates weights and biases to reduce prediction error.
6. **Repeat:** This process continues for the specified number of epochs.

## Example Usage

```python
model = Sequential([
    Layer(3),
    Layer(4, activation="relu"),
    Layer(2, activation="sigmoid")
], learning_rate=0.1, optimizer="batch", loss="mse")

train_x = [
    [0, 0, 0],
    [0, 1, 0]
]

train_y = [
    [0, 0],
    [1, 0]
]

model.fit(train_x, train_y, epoch=1000)

prediction = model.predic([0, 1, 0])
print(prediction)
```

*Note: This example demonstrates the intended API. The current implementation should be gradient-checked and validated for multi-output training before being considered production-ready.*

## What Can You Build With It?

Since this is a fully connected neural network, it can be used for learning and experimenting with:

| Application | Description |
|---|---|
| Binary Classification | Predicting yes/no outcomes |
| Multiclass Classification | Assigning data to multiple categories, with suitable output and loss logic |
| Regression | Predicting continuous numerical values |
| Pattern Recognition | Learning patterns from numerical input data |
| Boolean Logic | Learning AND, OR, XOR and similar functions |
| Simple Prediction Systems | Learning relationships between input features and target values |

### Practical Project Ideas

- Student performance prediction
- Basic spam classification using numerical features
- House price prediction
- Customer churn prediction
- Simple recommendation experiments
- Classification of small numerical datasets

## Limitations

This project is currently an educational neural network implementation, not a production-ready machine learning framework.

Current limitations include:

- No GPU acceleration.
- No matrix or tensor-based computation engine.
- No convolutional neural network layers.
- No recurrent neural network layers.
- No Transformer or attention architecture.
- No Adam or RMSProp optimizer.
- No mini-batch gradient descent.
- Softmax is not implemented.
- No dropout or regularization.
- No built-in model serialization or loading.
- No automatic dataset preprocessing.
- No numerical gradient checking yet.

Performance is also limited by Python-level loops and the absence of optimized numerical libraries.

## Why This Project?

Most machine learning frameworks provide ready-made implementations of neural networks, optimizers, and backpropagation.

This project takes a different approach: implementing these mechanisms manually to understand:

- How an individual neuron works.
- How layers connect to one another.
- How derivatives flow through a network.
- How backpropagation calculates gradients.
- How optimizers update model parameters.
- How a neural network learns from training data.

## Future Roadmap

- [ ] Numerical gradient checking
- [ ] Mini-batch gradient descent
- [ ] Adam optimizer
- [ ] RMSProp optimizer
- [ ] Xavier and He weight initialization
- [ ] Softmax activation and categorical cross-entropy
- [ ] Model saving and loading
- [ ] Training and validation metrics
- [ ] Regularization techniques
- [ ] Matrix-based computation
- [ ] CNN and other layer architectures

## Tech Stack

- Python
- Standard Python libraries (`math`, `random`)
- Custom activation and loss functions

No TensorFlow, PyTorch, NumPy, or other machine learning framework is used in the current implementation.

## Project Status

**Status: Work in Progress**

The core fully connected neural network architecture, forward propagation, backpropagation, and basic gradient descent optimizers have been implemented.

The project is actively evolving as more neural network concepts and optimization techniques are explored.

## License

Add your preferred open-source license before publishing.