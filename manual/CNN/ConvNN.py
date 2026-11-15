import numpy as np 

class CNN:

    def __init__(
        self,
        layers,
        loss,
        optimizer
    ):
        self.layers = layers
        self.loss = loss
        self.optimizer = optimizer

    def _forward(self, x):
        for layer in self.layers:
            x = layer._forward(x)
            print(layer.__class__.__name__, x.shape)
        return x

    def _backward(self, grad):
        for layer in self.layers:
            grad = layer._backward(grad)

    def _train_step(self, x, y):
        logits = self._forward(x)
        loss_value = self.loss._forward(logits, y)
        #grad = self.loss._backward(logits, y)
        #self._backward(grad)
        #self.optimizer.step(self.layers)
        return loss_value

    def fit(self, X, Y, epochs=10, batch_size = 32):
        for epoch in range(epochs):
            indicies = np.random.permutation(len(X))
            total_loss = 0
            for i in range(0, len(X), batch_size):
                batch = indicies[i:i+batch_size]
                total_loss += self._train_step(X[batch], Y[batch])
            print(f"Epoch {epoch + 1}, loss: {total_loss:.4f}")

    def predict(self, x):
        return np.argmax(self._forward(x), axis=-1)

