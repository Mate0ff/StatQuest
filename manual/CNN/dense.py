import numpy as np


class Dense:
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size

        self._init_weights()

    def _init_weights(self):
        # He initialization
        self.weights = np.random.randn(self.input_size, self.output_size) * np.sqrt(
            2 / self.input_size
        )

        self.bias = np.zeros((1, self.output_size))

    def _forward(self, x):
        self.x = x
        self.output = x @ self.weights + self.bias
        return self.output

    def _backward(self, x):
        pass
