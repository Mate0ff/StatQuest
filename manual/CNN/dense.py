import numpy as np


class Dense:
    def __init__(self, output_size):
        self.output_size = output_size
        self.weights = None

    def _forward(self, input):
        # (b, x)
        if self.weights is None:
            input_size = input.shape[1]
            self.weights = np.random.randn(input_size, self.output_size) * np.sqrt(
                2 / input_size
            )
            self.bias = np.zeros((1, self.output_size))
            self.dw = np.zeros_like(self.weights)
            self.db = np.zeros_like(self.bias)
        self.input = input
        return input @ self.weights + self.bias

    def _backward(self, grad):
        self.db = np.sum(grad, axis=0, keepdims=True)
        self.dw = self.input.T @ grad
        dx = grad @ self.weights.T
        return dx
