import numpy as np


class SoftmaxCrossEntropy:
    # y true (batch,class)
    def _forward(self, y_pred, y_true):  # y_pred (b, l), y_true (b, l)
        self.y_true = y_true
        y_pred = y_pred - np.max(y_pred, axis=-1, keepdims=True)
        exp = np.exp(y_pred)
        self.probs = exp / np.sum(exp, axis=-1, keepdims=True)
        y_pred = np.clip(self.probs, 1e-12, 1)
        loss = np.sum(-self.y_true * np.log(y_pred)) / self.y_true.shape[0]
        return loss

    def _backward(self):
        return (self.probs - self.y_true) / self.y_true.shape[0]  # batch size
