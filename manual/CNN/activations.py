import numpy as np


class ReLU:
    def _forward(self, input):
        return np.where(input > 0, input, 0)

    def _backward(self, input):
        return np.where(input > 0, 1, 0)


class Tanh:
    def _forward(self, input):
        return np.sinh(input) / np.cosh(input)

    def _backward(self, input):
        return 1 - np.power(self._forward(input), 2)


class Sigmoid:
    def _forward(self, input):
        return 1 / (1 + np.exp(-input))

    def _backward(self, input):
        return input * (1 - input)


class SoftMax:
    def _forward(self, input):
        input = input - np.max(input, axis=-1, keepdims=True)  # standarization
        exp = np.exp(input)  # exp
        self.probs = exp / np.sum(exp, axis=-1, keepdims=True)  # prob
        return self.probs

    def _backward(self, input):  # input vector [dp0, dp1, ..., dpn]
        p = self.probs
        J = np.diag(p) - np.outer(p, p)  # softmax derative
        return J @ input
