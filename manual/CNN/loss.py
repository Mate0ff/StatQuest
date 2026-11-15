import numpy as np

class SoftmaxCrossEntropy():
    def _forward(self, y_raw, y_true):
        y_raw = y_raw - np.max(y_raw, axis=1, keepdims=True)
        exp = np.exp(y_raw)
        self.probs = exp / np.sum(exp, axis=1, keepdims=True)
        self.target = y_true
        return -np.sum(y_true * np.log(self.probs + 1e-12)) / y_raw.shape[0]

    def _backward(self, y_pred, y_true): 
        return (y_pred - y_true) / y_true.shape[0]
