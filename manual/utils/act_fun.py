import numpy as np


def relu(z, derivative=False):
    """
    ReLU activation
    """
    if not derivative:
        return np.where(z > 0, z, 0)
    else:
        return np.where(z > 0, 1, 0)

def softmax(y_raw):
    """
    Softmax
    """
    y_raw = y_raw - np.max(y_raw, axis=-1, keepdims=True)
    exp = np.exp(y_raw)
    return exp / np.sum(exp, axis=-1, keepdims=True)