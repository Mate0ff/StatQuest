import numpy as np


class Dense:
    def __init__(self, output_size):
        self.output_size = output_size
        self.weights = None

    def _forward(self, x):
        if self.weights is None:
            input_size = x.shape[1]
            self.weights = np.random.randn(input_size, self.output_size) * np.sqrt(
                2 / input_size
            )
            self.bias = np.zeros((1, self.output_size))
            self.dw = np.zeros_like(self.weights)
            self.db = np.zeros_like(self.bias)
        self.x = x
        return x @ self.weights + self.bias

    def _backward(self, grad):
        self.db = np.sum(grad, axis=0, keepdims=True)
        self.dw = self.x.T @ grad
        dx = grad @ self.weights.T
        return dx
