import numpy as np


class CrossEntropy:
    def _forward(self, y_pred, y_true):
        return -np.sum(y_true * y_pred)

    def _backward(self, input):  # TODO
        pass
