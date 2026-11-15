import numpy as np

class Dense:
    def __init__(self, output_size):
        self.output_size = output_size
        self.weights = None

    def _forward(self, x):
        if self.weights is None:
            input_size = x.shape[1]
            self.weights = np.random.randn(input_size, self.output_size) * np.sqrt(
            2 / self.input_size)
            self.biases = np.zeros(self.output_size)
            self.d_weights = np.zeros_like(self.weights)
            self.d_biases = np.zeros_like(self.biases)
        self.x = x
        return x @ self.weights + self.biases

    def _backward(self, x):
        pass

