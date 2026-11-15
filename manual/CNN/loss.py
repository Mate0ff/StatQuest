import numpy as np

class SoftmaxCrossEntropy():
    def _forward(self, y_raw, y_true):
        y_raw = y_raw - np.max(y_raw, axis=-1, keepdims=True)
        exp = np.exp(y_raw)
        self.probs = exp / np.sum(exp, axis=-1, keepdims=True)
        self.target = y_true
        self.n = self.probs.size // self.probs.shape[-1]   # 1 bez batcha, N z batchem
        return -np.sum(y_true * np.log(self.probs + 1e-12)) / self.n

    def _backward(self):
        return (self.probs - self.target) / self.n