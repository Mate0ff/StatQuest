import numpy as np


class Flatten:

    def _forward(self, x):
        self.input_shape = x.shape
        return x.reshape(-1)

    def _backward(self, x):
        pass
