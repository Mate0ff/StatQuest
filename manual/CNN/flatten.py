import numpy as np


class Flatten:

    def _forward(self, x):
        self.input_shape = x.shape  # (b, f, x, x)
        return x.reshape(self.input_shape[0], -1)  # (batch, everything stacked)

    def _backward(self, grad):
        return grad.reshape(self.input_shape)
