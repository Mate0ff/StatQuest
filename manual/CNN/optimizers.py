class SGD:
    def __init__(self, learning_rate=0.001):
        self.learning_rate = learning_rate

    def _step(self, layers):
        for layer in layers:
            if hasattr(layer, "weights"):
                layer.weights -= self.learning_rate * layer.dw
            if hasattr(layer, "bias"):
                layer.bias -= self.learning_rate * layer.db
